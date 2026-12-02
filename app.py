"""Gradio web interface for Class Quality Assessor."""

from __future__ import annotations

import hmac
import json
import logging
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

import gradio as gr

from classscore.auth import create_jwt, derive_jwt_secret, verify_jwt
from classscore.config import Settings
from classscore.pipeline import assess_recording
from classscore.report import format_markdown_report
from classscore.scoring import AssessmentResult, VerifiedCriterion

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

_TOKEN_TTL_SECONDS = int(os.getenv("AUTH_TOKEN_TTL_SECONDS", "3600"))
_SERVER_BOOT_ID = uuid.uuid4().hex[:12]


def _dict_to_markdown(data: dict[str, Any]) -> str:
    criteria = [VerifiedCriterion(**c) for c in data["criteria"]]
    result = AssessmentResult(
        label=data["label"],
        score=data["score"],
        confidence=data["confidence"],
        mode=data["mode"],
        provider=data["provider"],
        assessable_weight_pct=data["assessable_weight_pct"],
        criteria=criteria,
        not_assessed=data["not_assessed"],
        strengths=data["strengths"],
        improvements=data["improvements"],
        signals=data["signals"],
        warnings=data["warnings"],
        processing_sec=data["processing_sec"],
        run_labels=data.get("run_labels"),
    )
    return format_markdown_report(result)


def _jwt_secret(cfg: Settings) -> str:
    return derive_jwt_secret(
        cfg.app_username,
        cfg.app_password,
        os.getenv("AUTH_SECRET", ""),
        boot_id=_SERVER_BOOT_ID,
    )


def _restore_session(token: str) -> tuple[bool, Any, Any, Any, str]:
    cfg = Settings.from_env()
    if not (cfg.app_username and cfg.app_password):
        return True, gr.update(visible=False), gr.update(visible=True), gr.update(visible=False), ""
    cleaned = token.strip() if token else ""
    sub = verify_jwt(cleaned, _jwt_secret(cfg))
    if sub and hmac.compare_digest(sub, cfg.app_username):
        return True, gr.update(visible=False), gr.update(visible=True), gr.update(visible=True), ""
    if cleaned:
        gr.Warning("Session expired or server restarted. Please sign in again.")
        return (
            False,
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            "> **Caution:** Session expired or server restarted — please sign in again.",
        )
    return False, gr.update(visible=True), gr.update(visible=False), gr.update(visible=False), ""


def _verify_login(username: str, password: str) -> tuple[bool, str, Any, Any, Any, str]:
    cfg = Settings.from_env()
    if not (cfg.app_username and cfg.app_password):
        return True, "", gr.update(visible=False), gr.update(visible=True), gr.update(visible=False), ""
    ok_user = hmac.compare_digest(username.strip(), cfg.app_username)
    ok_pass = hmac.compare_digest(password.strip(), cfg.app_password)
    if ok_user and ok_pass:
        logging.info("Sign-in succeeded.")
        token = create_jwt(cfg.app_username, _jwt_secret(cfg), ttl_seconds=_TOKEN_TTL_SECONDS)
        return True, token, gr.update(visible=False), gr.update(visible=True), gr.update(visible=True), ""
    logging.warning("Sign-in failed (invalid credentials).")
    return False, "", gr.update(visible=True), gr.update(visible=False), gr.update(visible=False), "Invalid username or password."


def _logout() -> tuple[bool, str, Any, Any, Any, str]:
    cfg = Settings.from_env()
    auth_required = bool(cfg.app_username and cfg.app_password)
    if auth_required:
        gr.Info("You have been signed out.")
    return (
        not auth_required,
        "",
        gr.update(visible=auth_required),
        gr.update(visible=not auth_required),
        gr.update(visible=False),
        "> **Signed out.** Please sign in to continue." if auth_required else "",
    )


def run_assessment(
    is_authenticated: bool,
    video_file: Any,
    video_url: str,
    vtt_file: Any,
    use_cache: bool,
    progress: gr.Progress = gr.Progress(),  # noqa: B008
) -> tuple[str, str | None, dict[str, Any]]:
    """Gradio handler for assessing an uploaded or linked class recording."""
    cfg = Settings.from_env()
    if (cfg.app_username and cfg.app_password) and not is_authenticated:
        return "### Authentication Required\nPlease sign in first.", None, {}

    v_path = video_file.name if video_file is not None else None
    t_path = vtt_file.name if vtt_file is not None else None

    def _on_progress(frac: float, msg: str) -> None:
        progress(frac, desc=msg)

    try:
        payload = assess_recording(
            video_path=v_path,
            video_url=video_url,
            vtt_path=t_path,
            settings=cfg,
            use_cache=use_cache,
            progress_cb=_on_progress,
        )
    except Exception as exc:
        return f"### Error\n{exc}", None, {}

    md = _dict_to_markdown(payload)
    tmp_json = Path(tempfile.gettempdir()) / "class_assessment_report.json"
    tmp_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return md, str(tmp_json), payload.get("signals", {})


def build_app(settings: Settings | None = None) -> gr.Blocks:
    """Build the Gradio Blocks UI."""
    cfg = settings or Settings.from_env()
    auth_required = bool(cfg.app_username and cfg.app_password)
    ai_status = f"ON ({cfg.judge_provider})" if cfg.allow_external_ai else "OFF (rule-based, limited)"
    frames_status = "ON (face-blurred)" if (cfg.allow_external_ai and cfg.send_frames) else "OFF"

    with gr.Blocks(title="Class Quality Assessor") as demo:
        auth_state = gr.State(value=not auth_required)
        token_box = gr.Textbox(value="", visible=False)

        with gr.Row():
            with gr.Column(scale=5):
                gr.Markdown("# Class Quality Assessor")
                gr.Markdown(
                    f"**External AI:** `{ai_status}` | **Send Frames:** `{frames_status}` | "
                    f"**Max Upload:** `{cfg.max_upload_mb} MB`"
                )
            with gr.Column(scale=1):
                logout_btn = gr.Button("Logout", variant="secondary", visible=False)

        with gr.Column(visible=auth_required) as login_panel:
            gr.Markdown("### Sign In")
            user_box = gr.Textbox(label="Username")
            pass_box = gr.Textbox(label="Password", type="password")
            login_btn = gr.Button("Sign In", variant="primary")
            login_msg = gr.Markdown("")

        with gr.Row(visible=not auth_required) as main_panel:
            with gr.Column(scale=1):
                video_input = gr.File(
                    label="Upload Class Recording (.mp4, .mkv, .mov, .webm)",
                    file_types=[".mp4", ".mkv", ".mov", ".webm", ".avi"],
                )
                url_input = gr.Textbox(
                    label="Or Recording Link (Direct HTTPS or Google Drive)",
                    placeholder="https://drive.google.com/file/d/...",
                )
                vtt_input = gr.File(
                    label="Optional Transcript (.vtt)",
                    file_types=[".vtt"],
                )
                use_cache = gr.Checkbox(label="Use result cache", value=True)
                assess_btn = gr.Button("Assess Recording", variant="primary")

            with gr.Column(scale=2):
                report_md = gr.Markdown("Upload a recording or paste a link, then click **Assess Recording**.")
                json_download = gr.File(label="Download JSON Report")
                with gr.Accordion("Measured Signals (JSON)", open=False):
                    signals_json = gr.JSON()

        demo.load(
            fn=_restore_session,
            inputs=[token_box],
            outputs=[auth_state, login_panel, main_panel, logout_btn, login_msg],
            js="() => [localStorage.getItem('cqa_jwt') || '']",
        ).then(
            fn=None,
            inputs=[auth_state],
            js="(authed) => { if (!authed) localStorage.removeItem('cqa_jwt'); }",
        )

        for trigger in (login_btn.click, pass_box.submit):
            trigger(
                fn=_verify_login,
                inputs=[user_box, pass_box],
                outputs=[auth_state, token_box, login_panel, main_panel, logout_btn, login_msg],
            ).then(
                fn=None,
                inputs=[token_box],
                js="(t) => { if (t) { localStorage.setItem('cqa_jwt', t); } else { localStorage.removeItem('cqa_jwt'); } }",
            )

        logout_btn.click(
            fn=_logout,
            inputs=[],
            outputs=[auth_state, token_box, login_panel, main_panel, logout_btn, login_msg],
        ).then(
            fn=None,
            js="() => { localStorage.removeItem('cqa_jwt'); }",
        )

        assess_btn.click(
            fn=run_assessment,
            inputs=[auth_state, video_input, url_input, vtt_input, use_cache],
            outputs=[report_md, json_download, signals_json],
        )

    return demo


if __name__ == "__main__":
    cfg = Settings.from_env()
    app = build_app(cfg)
    app.queue(default_concurrency_limit=1)
    app.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        share=False,
    )
