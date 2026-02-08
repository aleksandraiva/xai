# Just templates for the different orange text boxes

import streamlit as st
import markdown
import textwrap


def _render_box(prefix: str, text: str | None, big: bool, html: str | None) -> None:
    if html is not None:
        # Always prepend prefix if provided, even for HTML
        content = f"{prefix}{html}"
    else:
        # Treat None as empty string to avoid "None" showing up.
        raw_text = text or ''
        
        # Dedent text to remove leading indentation from multiline strings
        raw_text = textwrap.dedent(raw_text).strip()
        
        # Convert markdown to HTML
        # We strip the outer <p> tags that markdown adds by default for single lines
        rendered_html = markdown.markdown(raw_text)
        if rendered_html.startswith("<p>") and rendered_html.endswith("</p>"):
            rendered_html = rendered_html[3:-4]
            
        content = f"{prefix}{rendered_html}"

    inner = f"<h3 style=\"margin: 0;\">{content}</h3>" if big else content

    st.markdown(
        f"""
        <div style="
            width: 100%;
            box-sizing: border-box;
            border-left: 0.4rem solid var(--primary-color);
            background-color: rgba(251, 84, 9, 0.08);
            padding: 0.75rem 1rem;
            border-radius: 0.25rem;
            margin-bottom: 1rem;
        ">
            {inner}
        </div>
        """,
        unsafe_allow_html=True,
    )


def text_box(text: str | None = None, *, big: bool = False, html: str | None = None) -> None:
    _render_box("", text, big, html)


def text_warning(text: str | None = None, *, big: bool = False, html: str | None = None) -> None:
    _render_box("⚠   ", text, big, html)


def text_success(text: str | None = None, *, big: bool = False, html: str | None = None) -> None:
    _render_box("✓   ", text, big, html)


# Example usage (do not execute on import):
# 
# text_box("Sample text.")
# text_warning("Warning message.", big=True)
# text_success("Success message.")
# text_warning(html="<b>Custom HTML content</b>", big=True)