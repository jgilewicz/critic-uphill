from collections.abc import Callable
from pathlib import Path

W, H = 880, 470
CX, HALF = 440.0, 360.0
INK, MUTED, GRID = "#1f2328", "#59636e", "#d0d7de"
BLUE, GREEN, RED = "#0969da", "#1a7f37", "#cf222e"
Q_TOP, Q_BOT = 80.0, 200.0
J_TOP, J_BOT = 290.0, 420.0
MEMBERS = [-0.7, -0.3, 0.25, 0.55, 0.9]
CAPTION = "perturbation of the actor weights (actor at 0), toy illustration"


def px(x: float) -> float:
    return CX + HALF * x


def critic_y(x: float) -> float:
    return Q_TOP + 0.8 * (Q_BOT - Q_TOP) * x * x


def true_return(x: float) -> float:
    return 0.45 + 0.30 * x - 0.10 * x * x


def true_y(x: float) -> float:
    return J_BOT - (J_BOT - J_TOP) * true_return(x) / 0.7


def curve(fn: Callable[[float], float], color: str) -> str:
    xs = [i / 40 - 1.0 for i in range(81)]
    pts = " ".join(f"{px(x):.1f},{fn(x):.1f}" for x in xs)
    return (
        f'<polyline points="{pts}" fill="none" stroke="{color}" '
        'stroke-width="3" stroke-linejoin="round"/>'
    )


def text(x: float, y: float, s: str, **kw: str) -> str:
    attrs = {
        "fill": INK,
        "font-size": "15",
        "text-anchor": "start",
        "stroke": "#ffffff",
        "stroke-width": "5",
        "paint-order": "stroke",
    }
    attrs.update({k.replace("_", "-"): v for k, v in kw.items()})
    a = " ".join(f'{k}="{v}"' for k, v in attrs.items())
    return f'<text x="{x:.1f}" y="{y:.1f}" {a}>{s}</text>'


def circle(x: float, y: float, r: float, fill: str) -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}"/>'


def line(x1: float, y1: float, x2: float, y2: float, **kw: str) -> str:
    attrs = {"stroke": GRID, "stroke-width": "1.5"}
    attrs.update({k.replace("_", "-"): v for k, v in kw.items()})
    a = " ".join(f'{k}="{v}"' for k, v in attrs.items())
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" {a}/>'
    )


def header() -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
        f'width="{W}" height="{H}" role="img" aria-labelledby="t d" '
        'font-family="Helvetica, Arial, sans-serif">',
        '<title id="t">Critic Uphill concept figure, schematic</title>',
        '<desc id="d">Schematic: the critic score peaks at the actor and '
        "falls with distance, while the true return is higher for members "
        "on one side, including the farthest member.</desc>",
        f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="12" '
        f'fill="#ffffff" stroke="{GRID}" stroke-width="2"/>',
        text(
            40,
            38,
            "Critic estimate Q1 along a perturbation direction (schematic)",
            font_weight="bold",
        ),
        text(
            40,
            268,
            "True return J along the same direction (schematic)",
            font_weight="bold",
        ),
    ]


def axes() -> list[str]:
    parts = [
        line(px(-1) - 10, bot + 12, px(1) + 10, bot + 12, stroke_width="2")
        for bot in (Q_BOT, J_BOT)
    ]
    parts.append(
        line(
            CX,
            Q_TOP - 24,
            CX,
            J_BOT + 12,
            stroke=INK,
            stroke_dasharray="5 5",
        )
    )
    parts += [curve(critic_y, BLUE), curve(true_y, GREEN)]
    parts.append(
        line(
            px(-1),
            true_y(0),
            px(1),
            true_y(0),
            stroke=MUTED,
            stroke_dasharray="2 5",
        )
    )
    parts.append(text(px(1) + 8, true_y(0) + 5, "actor J", fill=MUTED))
    return parts


def member(x: float) -> list[str]:
    better = true_return(x) > true_return(0.0)
    color = GREEN if better else RED
    rank = sorted(MEMBERS, key=abs).index(x) + 1
    small = {"text_anchor": "middle", "font_size": "13"}
    return [
        line(px(x), critic_y(x), px(x), true_y(x), stroke_dasharray="3 4"),
        circle(px(x), critic_y(x), 8, BLUE),
        text(px(x), critic_y(x) - 14, f"rank {rank}", fill=BLUE, **small),
        circle(px(x), true_y(x), 8, color),
        text(
            px(x),
            true_y(x) + 26,
            "better" if better else "worse",
            fill=color,
            **small,
        ),
    ]


def annotations() -> list[str]:
    best = max(MEMBERS, key=true_return)
    diamond = (
        f"{CX},{Q_TOP - 12} {CX + 10},{Q_TOP} {CX},{Q_TOP + 12} "
        f"{CX - 10},{Q_TOP}"
    )
    return [
        f'<circle cx="{px(best):.1f}" cy="{true_y(best):.1f}" r="14" '
        f'fill="none" stroke="{GREEN}" stroke-width="2.5"/>',
        f'<polygon points="{diamond}" fill="{INK}"/>',
        text(CX + 16, Q_TOP + 70, "actor = peak of its own critic"),
        text(
            px(1) - 10,
            Q_BOT - 2,
            "score falls with distance",
            text_anchor="end",
            fill=BLUE,
        ),
        text(
            px(best) - 22,
            true_y(best) - 28,
            "higher true return, ranked last by distance",
            text_anchor="end",
            fill=GREEN,
        ),
        text(CX, H - 22, CAPTION, text_anchor="middle", fill=MUTED),
    ]


def build() -> str:
    parts = header() + axes()
    for x in MEMBERS:
        parts += member(x)
    parts += annotations()
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "docs/assets/hero.svg"
    out.write_text(build())
    print(f"wrote {out}")
