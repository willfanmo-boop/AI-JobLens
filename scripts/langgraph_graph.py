import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.graph import build_default_chat_graph

if __name__ == "__main__":
    app = build_default_chat_graph()
    out = Path(__file__).resolve().parent / "langgraph_graph.png"
    out.write_bytes(app.get_graph().draw_mermaid_png())
    print(f"图已保存到: {out}")