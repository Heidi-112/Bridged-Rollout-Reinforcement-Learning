# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "matplotlib>=3.8,<4",
# ]
# ///
"""Render privacy-safe English and Chinese BroRL architecture figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path as MplPath


OUTPUT_DIR = Path(__file__).resolve().parent

INK = "#19232D"
MUTED = "#556573"
BORDER = "#B6C1CA"
PANEL_FILL = "#F5F7F9"
PANEL_HEADER = "#E8EDF1"
CARD_FILL = "#FCFDFE"
CARD_ACCENT = "#687E8F"

# A consistent medium-saturation palette. Hue carries workflow meaning while
# lightness and saturation remain deliberately close across all five colors.
CONTROL = "#61889E"
MODEL = "#619E81"
RESULT = "#9E6561"
UPDATE = "#7F619E"
LIFECYCLE = "#9E8961"


TEXT = {
    "en": {
        "title": "BroRL: Bridged Rollout Reinforcement Learning",
        "subtitle": "Training · reliable transport · remote agent execution",
        "train_panel": "Training Cluster",
        "train_subtitle": "slime / Ray",
        "relay_panel": "Transport",
        "relay_subtitle": "control + callback",
        "roll_panel": "Execution Layer",
        "roll_subtitle": "ROLL / Harbor / Docker",
        "trainer": "Async Trainer",
        "trainer_detail": "step orchestration",
        "generate": "BroRL Generate",
        "generate_detail": "session + rollout contract",
        "sglang": "SGLang Engines",
        "sglang_detail": "model generation",
        "proxy": "BroProxyServer",
        "proxy_detail": "token IDs + logprobs\nloss masks",
        "actor": "Megatron Actor",
        "actor_detail": "policy optimization",
        "sampling": "Sampling + GRPO",
        "sampling_detail": "bounded candidates",
        "control_relay": "Relay B",
        "control_relay_detail": "durable request\nstate",
        "control_client": "ROLL-side\nClient",
        "control_client_detail": "WebSocket bridge",
        "callback_relay": "Durable Relay",
        "callback_relay_detail": "submit / query / ack",
        "ingress": "A Ingress",
        "ingress_detail": "reachable\ngateway",
        "contract": "Reliability Contract",
        "contract_detail": "stable request identity\ndurable result delivery\nbounded retries",
        "roll_server": "ROLL Server",
        "roll_server_detail": "start / status / cancel",
        "local_proxy": "Local Proxy",
        "local_proxy_detail": "stable agent endpoint\ncompletion outbox",
        "image_runner": "Image Runner",
        "image_runner_detail": "immutable digest\nreference protection",
        "harbor": "Harbor + Agent",
        "harbor_detail": "agent loop + terminal state",
        "task": "Task Environment",
        "task_detail": "container + verifier",
        "control_flow": "Control request / response",
        "model_flow": "Model request / response",
        "result_flow": "Terminal result",
        "update_flow": "reward → advantage → update",
        "weight_sync": "weight sync",
        "legend_control": "control plane",
        "legend_model": "model callback",
        "legend_result": "terminal result",
        "legend_update": "training update",
        "legend_lifecycle": "execution lifecycle",
    },
    "zh": {
        "title": "BroRL：桥接式 Rollout 强化学习系统",
        "subtitle": "训练 · 可靠传输 · 远程智能体执行",
        "train_panel": "训练集群",
        "train_subtitle": "slime / Ray",
        "relay_panel": "可靠传输层",
        "relay_subtitle": "控制 + 回调",
        "roll_panel": "远程执行层",
        "roll_subtitle": "ROLL / Harbor / Docker",
        "trainer": "异步训练器",
        "trainer_detail": "step 编排",
        "generate": "BroRL Generate",
        "generate_detail": "会话与 rollout 合约",
        "sglang": "SGLang 推理引擎",
        "sglang_detail": "模型生成",
        "proxy": "BroProxyServer",
        "proxy_detail": "token IDs + logprobs\nloss masks",
        "actor": "Megatron Actor",
        "actor_detail": "策略优化",
        "sampling": "动态采样 + GRPO",
        "sampling_detail": "有界候选集",
        "control_relay": "Relay B",
        "control_relay_detail": "持久化请求状态",
        "control_client": "ROLL 侧客户端",
        "control_client_detail": "WebSocket 桥接",
        "callback_relay": "持久化 Relay",
        "callback_relay_detail": "submit / query / ack",
        "ingress": "A 入口",
        "ingress_detail": "可达性网关",
        "contract": "可靠性合约",
        "contract_detail": "稳定请求标识\n持久化结果交付\n有界重试",
        "roll_server": "ROLL Server",
        "roll_server_detail": "start / status / cancel",
        "local_proxy": "本地代理",
        "local_proxy_detail": "稳定 Agent 入口\n完成通知 outbox",
        "image_runner": "镜像运行器",
        "image_runner_detail": "不可变 digest\n活跃引用保护",
        "harbor": "Harbor + Agent",
        "harbor_detail": "Agent 循环与终态",
        "task": "任务环境",
        "task_detail": "容器 + verifier",
        "control_flow": "控制请求 / 响应",
        "model_flow": "模型请求 / 响应",
        "result_flow": "最终结果",
        "update_flow": "奖励 → 优势 → 更新",
        "weight_sync": "权重同步",
        "legend_control": "控制链路",
        "legend_model": "模型回调",
        "legend_result": "最终结果",
        "legend_update": "训练更新",
        "legend_lifecycle": "执行生命周期",
    },
}


def fonts(lang: str) -> tuple[FontProperties, FontProperties]:
    family = "Noto Sans CJK SC" if lang == "zh" else "DejaVu Sans"
    return FontProperties(family=family), FontProperties(family=family, weight="bold")


def fit_text(
    ax: plt.Axes,
    text: mpl.text.Text,
    *,
    max_width: float,
    max_height: float,
    min_size: float,
) -> None:
    """Shrink a text artist to a fixed data-coordinate box."""

    width_px = abs(ax.transData.transform((max_width, 0))[0] - ax.transData.transform((0, 0))[0])
    height_px = abs(ax.transData.transform((0, max_height))[1] - ax.transData.transform((0, 0))[1])
    for _ in range(3):
        ax.figure.canvas.draw()
        bbox = text.get_window_extent(renderer=ax.figure.canvas.get_renderer())
        if bbox.width <= width_px and bbox.height <= height_px:
            return
        scale = min(width_px / max(bbox.width, 1.0), height_px / max(bbox.height, 1.0), 1.0)
        new_size = max(min_size, text.get_fontsize() * scale * 0.96)
        if new_size >= text.get_fontsize():
            break
        text.set_fontsize(new_size)
    ax.figure.canvas.draw()
    bbox = text.get_window_extent(renderer=ax.figure.canvas.get_renderer())
    if bbox.width > width_px + 0.5 or bbox.height > height_px + 0.5:
        raise RuntimeError(
            f"text does not fit its container after scaling: {text.get_text()!r}, "
            f"actual=({bbox.width:.1f}, {bbox.height:.1f}), "
            f"limit=({width_px:.1f}, {height_px:.1f})"
        )


def panel(
    ax: plt.Axes,
    regular: FontProperties,
    bold: FontProperties,
    xy: tuple[float, float],
    width: float,
    height: float,
    title: str,
    subtitle: str,
) -> None:
    x, y = xy
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.02,rounding_size=0.10",
            linewidth=1.1,
            edgecolor=BORDER,
            facecolor=PANEL_FILL,
            zorder=0,
        )
    )
    header = Rectangle((x, y + height - 0.72), width, 0.72, linewidth=0, facecolor=PANEL_HEADER, zorder=1)
    ax.add_patch(header)
    title_text = ax.text(
        x + 0.23,
        y + height - 0.27,
        title,
        fontproperties=bold,
        fontsize=14.0,
        color=INK,
        va="center",
    )
    subtitle_text = ax.text(
        x + width - 0.23,
        y + height - 0.29,
        subtitle,
        fontproperties=regular,
        fontsize=9.1,
        color=MUTED,
        va="center",
        ha="right",
    )
    fit_text(ax, title_text, max_width=width * 0.55, max_height=0.42, min_size=9.0)
    fit_text(ax, subtitle_text, max_width=width * 0.36, max_height=0.34, min_size=6.8)
    title_text.set_clip_path(header)
    subtitle_text.set_clip_path(header)


def node(
    ax: plt.Axes,
    regular: FontProperties,
    bold: FontProperties,
    xy: tuple[float, float],
    width: float,
    height: float,
    title: str,
    detail: str,
    *,
    title_size: float = 10.8,
    detail_size: float = 8.2,
) -> None:
    x, y = xy
    card = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.025,rounding_size=0.065",
        linewidth=1.0,
        edgecolor=BORDER,
        facecolor=CARD_FILL,
        zorder=4,
    )
    ax.add_patch(card)
    ax.add_patch(Rectangle((x, y), 0.075, height, linewidth=0, facecolor=CARD_ACCENT, zorder=5))
    title_text = ax.text(
        x + 0.19,
        y + height * 0.64,
        title,
        fontproperties=bold,
        fontsize=title_size,
        color=INK,
        va="center",
        zorder=6,
    )
    detail_text = ax.text(
        x + 0.19,
        y + height * 0.28,
        detail,
        fontproperties=regular,
        fontsize=detail_size,
        color=MUTED,
        va="center",
        linespacing=1.15,
        zorder=6,
    )
    fit_text(ax, title_text, max_width=width - 0.34, max_height=height * 0.40, min_size=6.4)
    fit_text(ax, detail_text, max_width=width - 0.34, max_height=height * 0.43, min_size=5.8)
    title_text.set_clip_path(card)
    detail_text.set_clip_path(card)


def arrow(
    ax: plt.Axes,
    points: list[tuple[float, float]],
    *,
    color: str,
    style: str = "-|>",
    dashed: bool = False,
    width: float = 2.4,
    head_scale: float = 11.5,
    zorder: int = 3,
) -> None:
    path = MplPath(points, [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1))
    ax.add_patch(
        FancyArrowPatch(
            path=path,
            arrowstyle=style,
            mutation_scale=head_scale,
            linewidth=width,
            linestyle=(0, (4, 3)) if dashed else "solid",
            color=color,
            shrinkA=0,
            shrinkB=0,
            capstyle="round",
            joinstyle="round",
            zorder=zorder,
        )
    )


def label(
    ax: plt.Axes,
    bold: FontProperties,
    x: float,
    y: float,
    text: str,
    color: str,
) -> None:
    ax.text(
        x,
        y,
        text,
        fontproperties=bold,
        fontsize=8.9,
        color=color,
        ha="center",
        va="center",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.97},
        zorder=8,
    )


def legend_item(
    ax: plt.Axes,
    regular: FontProperties,
    x: float,
    text: str,
    color: str,
    *,
    dashed: bool = False,
) -> None:
    ax.plot([x, x + 0.40], [0.39, 0.39], color=color, linewidth=2.6, linestyle=(0, (4, 3)) if dashed else "solid")
    ax.text(x + 0.50, 0.39, text, fontproperties=regular, fontsize=8.7, color=INK, va="center")


def render(lang: str) -> plt.Figure:
    t = TEXT[lang]
    regular, bold = fonts(lang)
    fig, ax = plt.subplots(figsize=(16, 9))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    title_size = 19.5 if lang == "zh" else 18.8
    ax.text(0.42, 8.69, t["title"], fontproperties=bold, fontsize=title_size, color=INK, va="center")
    ax.text(15.58, 8.68, t["subtitle"], fontproperties=regular, fontsize=10.0, color=MUTED, ha="right", va="center")

    panel(ax, regular, bold, (0.38, 0.78), 6.30, 7.50, t["train_panel"], t["train_subtitle"])
    panel(ax, regular, bold, (6.96, 0.78), 3.55, 7.50, t["relay_panel"], t["relay_subtitle"])
    panel(ax, regular, bold, (10.79, 0.78), 4.83, 7.50, t["roll_panel"], t["roll_subtitle"])

    node(ax, regular, bold, (0.72, 6.52), 2.45, 0.93, t["trainer"], t["trainer_detail"])
    node(ax, regular, bold, (3.77, 6.52), 2.45, 0.93, t["generate"], t["generate_detail"], title_size=10.1)
    node(ax, regular, bold, (0.72, 4.65), 2.45, 0.93, t["sglang"], t["sglang_detail"], title_size=10.2)
    node(ax, regular, bold, (3.77, 4.65), 2.45, 0.93, t["proxy"], t["proxy_detail"], detail_size=7.7)
    node(ax, regular, bold, (0.72, 2.42), 2.45, 0.93, t["actor"], t["actor_detail"])
    node(ax, regular, bold, (3.77, 2.42), 2.45, 0.93, t["sampling"], t["sampling_detail"], title_size=10.0)

    node(ax, regular, bold, (7.20, 6.52), 1.40, 0.93, t["control_relay"], t["control_relay_detail"], title_size=9.3, detail_size=7.0)
    node(
        ax,
        regular,
        bold,
        (8.96, 6.52),
        1.32,
        0.93,
        t["control_client"],
        t["control_client_detail"],
        title_size=7.9,
        detail_size=6.8,
    )
    node(ax, regular, bold, (7.20, 4.65), 1.70, 1.05, t["callback_relay"], t["callback_relay_detail"], title_size=9.3, detail_size=7.3)
    node(ax, regular, bold, (9.23, 4.65), 1.15, 1.05, t["ingress"], t["ingress_detail"], title_size=8.6, detail_size=7.2)
    ax.text(8.73, 1.95, t["contract"], fontproperties=bold, fontsize=10.0, color=INK, ha="center")
    ax.text(
        8.73,
        1.47,
        t["contract_detail"],
        fontproperties=regular,
        fontsize=8.8,
        color=MUTED,
        ha="center",
        va="center",
        linespacing=1.45,
    )

    node(ax, regular, bold, (11.23, 6.52), 3.95, 0.93, t["roll_server"], t["roll_server_detail"])
    node(ax, regular, bold, (11.23, 4.73), 2.18, 1.00, t["local_proxy"], t["local_proxy_detail"], title_size=10.2, detail_size=7.7)
    node(ax, regular, bold, (13.73, 4.73), 1.45, 1.00, t["image_runner"], t["image_runner_detail"], title_size=8.8, detail_size=7.1)
    node(ax, regular, bold, (11.23, 2.97), 3.95, 1.02, t["harbor"], t["harbor_detail"])
    node(ax, regular, bold, (11.23, 1.42), 3.95, 0.93, t["task"], t["task_detail"])

    # Control requests travel down through Relay B and the long-lived tunnel
    # client. Worker HTTP responses return through the same route.
    arrow(ax, [(6.22, 7.00), (7.20, 7.00)], color=CONTROL, dashed=True, style="<|-|>", head_scale=10.5)
    arrow(ax, [(8.60, 7.00), (8.96, 7.00)], color=CONTROL, dashed=True, style="<|-|>", head_scale=9.0)
    arrow(ax, [(10.28, 7.00), (11.23, 7.00)], color=CONTROL, dashed=True, style="<|-|>", head_scale=10.5)
    label(ax, bold, 8.73, 6.18, t["control_flow"], CONTROL)

    # Model requests and responses use one dedicated bidirectional lane.
    arrow(ax, [(11.23, 5.40), (10.38, 5.40)], color=MODEL, style="<|-|>")
    arrow(ax, [(9.23, 5.40), (8.90, 5.40)], color=MODEL, style="<|-|>")
    arrow(ax, [(7.20, 5.40), (6.22, 5.40)], color=MODEL, style="<|-|>")
    label(ax, bold, 10.78, 5.68, t["model_flow"], MODEL)

    # Terminal results share the relay components but have a separate lane.
    arrow(ax, [(12.30, 6.52), (12.30, 5.73)], color=RESULT)
    arrow(ax, [(11.23, 4.84), (10.38, 4.84)], color=RESULT)
    arrow(ax, [(9.23, 4.84), (8.90, 4.84)], color=RESULT)
    arrow(ax, [(7.20, 4.84), (6.22, 4.84)], color=RESULT)
    label(ax, bold, 10.79, 4.55, t["result_flow"], RESULT)

    # Cluster-local data and policy update loop.
    arrow(ax, [(3.17, 6.75), (3.77, 6.75)], color=UPDATE)
    arrow(ax, [(5.00, 6.52), (5.00, 5.58)], color=UPDATE, style="<|-|>")
    arrow(ax, [(5.00, 4.65), (5.00, 3.35)], color=UPDATE)
    arrow(ax, [(3.77, 2.88), (3.17, 2.88)], color=UPDATE)
    arrow(ax, [(1.95, 3.35), (1.95, 4.65)], color=UPDATE)
    arrow(ax, [(3.17, 5.12), (3.77, 5.12)], color=MODEL, style="<|-|>")
    label(ax, bold, 4.72, 3.84, t["update_flow"], UPDATE)
    label(ax, bold, 1.95, 4.00, t["weight_sync"], UPDATE)

    # Remote task and image lifecycle.
    arrow(ax, [(14.46, 6.52), (14.46, 5.73)], color=LIFECYCLE)
    arrow(ax, [(14.46, 4.73), (14.46, 3.99)], color=LIFECYCLE)
    arrow(ax, [(13.20, 2.97), (13.20, 2.35)], color=LIFECYCLE, style="<|-|>")
    arrow(ax, [(11.55, 3.99), (11.55, 4.73)], color=MODEL, style="<|-|>")

    legend_item(ax, regular, 0.65, t["legend_control"], CONTROL, dashed=True)
    legend_item(ax, regular, 2.70, t["legend_model"], MODEL)
    legend_item(ax, regular, 5.45, t["legend_result"], RESULT)
    legend_item(ax, regular, 8.25, t["legend_update"], UPDATE)
    legend_item(ax, regular, 11.10, t["legend_lifecycle"], LIFECYCLE)

    return fig


def save(lang: str, stem: str) -> None:
    fig = render(lang)
    fig.savefig(OUTPUT_DIR / f"{stem}.svg")
    fig.savefig(OUTPUT_DIR / f"{stem}.png", dpi=220)
    plt.close(fig)


def main() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
            # Convert labels to paths so both language variants render
            # consistently on GitHub without requiring local CJK fonts.
            "svg.fonttype": "path",
        }
    )
    save("en", "system_architecture")
    save("zh", "system_architecture_zh")


if __name__ == "__main__":
    main()
