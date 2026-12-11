"""Speech Mirror Streamlit entry point.

Run with:
    python -m streamlit run app.py
"""

from __future__ import annotations


def _main() -> None:
    try:
        from web.app import main
    except ModuleNotFoundError as exc:
        if exc.name == "streamlit":
            raise SystemExit(
                "当前 Python 环境未安装 Streamlit。请先建立 Python 3.10 环境，"
                "安装 web/requirements-web.txt 后运行："
                "python -m streamlit run app.py"
            ) from exc
        raise

    main()


if __name__ == "__main__":
    _main()
