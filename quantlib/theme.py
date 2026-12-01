"""Section 1 of the original func_lib: Plotly dark theme, its light partner, and small chart helpers.

Importing this module registers the quant_dark template and makes it the default. Every chart function
draws in the dark theme. For a light chart, draw it as usual and pass it through light():

    fig = func_lib.plot_backtest(...)
    func_lib.light(fig).show()

light() changes colours only. The data, the layout and the original figure are left as they were.
"""

import math
import re

import plotly.graph_objects as go
import plotly.io as pio


# =============================================================================
# 1. Plotly dark theme
# =============================================================================
BG = '#0e1117'
PALETTE = ['#4CC9F0', '#C8794A', '#43AA8B', '#F9C74F', '#9D4EDD', '#F8961E', '#90BE6D']   # second colour: copper (was magenta #F72585)
UP, DOWN, NEUTRAL = '#43AA8B', '#F94144', '#8d99ae'

RANGE_SELECTOR = dict(buttons=[
    dict(count=1, label='1M', step='month', stepmode='backward'),
    dict(count=6, label='6M', step='month', stepmode='backward'),
    dict(count=1, label='YTD', step='year', stepmode='todate'),
    dict(count=1, label='1Y', step='year', stepmode='backward'),
    dict(step='all', label='All'),
], bgcolor='#1b1f2a', activecolor='#3a3f4b', font=dict(color='#e6e6e6'),
    x=0, xanchor='left', y=1.02, yanchor='bottom')   # top-left, just above the plot; the legend is at the bottom

THEME_MARGIN = dict(l=60, r=30, t=110, b=50)   # t: room for title + subtitle above the range buttons


def set_plotly_theme():
    """Register the 'quant_dark' and 'quant_light' templates and make quant_dark the default for all figures."""
    dark = dict(
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        font=dict(family='Inter, "Segoe UI", Helvetica, Arial, sans-serif', size=13, color='#e6e6e6'),
        # Title pinned to the top edge, so a subtitle line grows downward into the margin rather than
        # into the range buttons / legend / subplot titles that sit just above the plot area
        title=dict(font=dict(size=20, color='#ffffff'), x=0.01, xanchor='left',
                   yref='container', y=1, yanchor='top', pad=dict(t=14),
                   subtitle=dict(font=dict(size=13, color='#9aa3b2'))),
        colorway=PALETTE,
        hovermode='x unified',
        hoverlabel=dict(bgcolor='#1b1f2a', bordercolor='#3a3f4b', font=dict(color='#e6e6e6')),
        # Legend centred along the bottom edge of the figure. At the top it collides with the range buttons,
        # subplot titles and long titles once the window is narrow; down here Plotly grows the bottom
        # margin to fit it, so it can wrap onto as many rows as it needs at any width.
        legend=dict(orientation='h', yref='container', y=0, yanchor='bottom', xanchor='center', x=0.5,
                    bgcolor='rgba(0,0,0,0)'),
        margin=THEME_MARGIN,
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.07)', zeroline=False,
                   showline=True, linecolor='#3a3f4b'),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.07)', zeroline=False,
                   showline=True, linecolor='#3a3f4b'),
    )
    pio.templates['quant_dark'] = go.layout.Template(layout=dark)
    pio.templates['quant_light'] = go.layout.Template(layout=_recolor(dark))   # the same layout, every colour through light_color()
    pio.templates.default = 'plotly_dark+quant_dark'


# =============================================================================
# 1b. Light theme: every dark-theme colour has one light-theme partner
# =============================================================================
# A colour keeps its hue and changes only its lightness, in the OKLab colour space (lightness L runs from 0 to 1):
# the dark background becomes paper, white text becomes ink, and a bright line becomes a deeper line of the same hue.
# Coloured values do not turn over fully (a bright yellow turned over would be brown); they go to a medium band,
# deep enough to read on paper (contrast 3:1 or better against BG_LIGHT) and light enough to keep their colour.
_L_BG, _L_PAPER, _L_INK = 0.19, 0.975, 0.24         # neutral colours: dark background -> paper; white -> ink
_PAPER_AB = (0.0010, 0.0045)                        # a faint warm tint for the paper
_GAMMA = 0.80                                       # < 1 gives grey text and axis lines a little more weight
_C_KNOTS = ((_L_BG, _L_PAPER), (0.60, 0.62), (1.00, 0.48))   # (lightness in, lightness out) for a fully coloured value
_C_FULL = 0.10                                      # colourfulness (OKLab chroma) at which a value counts as fully coloured
_NAMED = {'white': (255, 255, 255), 'black': (0, 0, 0), 'gray': (128, 128, 128), 'grey': (128, 128, 128),
          'lightgray': (211, 211, 211), 'lightgrey': (211, 211, 211), 'silver': (192, 192, 192),
          'red': (255, 0, 0), 'green': (0, 128, 0), 'blue': (0, 0, 255)}
_HEX = re.compile(r'^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$')
_RGB = re.compile(r'^rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*(?:,\s*([\d.]+)\s*)?\)$')


def _to_oklab(r, g, b):
    lin = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4   # noqa: E731
    r, g, b = lin(r), lin(g), lin(b)
    l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def _from_oklab(L, a, b):
    l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    return (4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
            -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
            -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s)


def _light_rgb(r, g, b):
    """(r, g, b) in 0..255 for the dark theme -> (r, g, b) in 0..255 for the light theme."""
    L, a, b_ = _to_oklab(r / 255, g / 255, b / 255)
    t = min(max((L - _L_BG) / (1 - _L_BG), 0), 1)                   # 0 at the dark background, 1 at white
    grey = _L_PAPER - t ** _GAMMA * (_L_PAPER - _L_INK)             # where a neutral colour goes
    (x0, y0), (x1, y1), (x2, y2) = _C_KNOTS                         # where a fully coloured one goes
    col = y0 if L <= x0 else y0 + (L - x0) * (y1 - y0) / (x1 - x0) if L <= x1 else y1 + (min(L, x2) - x1) * (y2 - y1) / (x2 - x1)
    chroma = math.hypot(a, b_)
    w = min(chroma / _C_FULL, 1)
    L2 = grey * (1 - w) + col * w
    tint = min(max((0.03 - chroma) / 0.02, 0), 1) * (1 - t) ** 4     # the background's faint cool tint gives way to the paper's
    a2 = a * (1 - tint) + _PAPER_AB[0] * tint
    b2 = b_ * (1 - tint) + _PAPER_AB[1] * tint
    out = _from_oklab(L2, a2, b2)
    for _ in range(40):                                             # out of range: reduce colourfulness, never hue or lightness
        if all(-1e-4 <= c <= 1 + 1e-4 for c in out):
            break
        a2 *= 0.95; b2 *= 0.95
        out = _from_oklab(L2, a2, b2)
    unlin = lambda c: 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055   # noqa: E731
    return tuple(int(round(255 * unlin(min(max(c, 0), 1)))) for c in out)


def light_color(color):
    """The light-theme partner of a dark-theme colour.

    Accepts '#rrggbb', '#rgb', 'rgb(r,g,b)', 'rgba(r,g,b,a)' (the alpha is kept) and a few names (white, black, gray).
    Anything else, such as a number or a name it does not know, is returned unchanged.
    """
    if not isinstance(color, str):
        return color
    c = color.strip()
    m = _HEX.match(c)
    if m:
        h = m.group(1)
        h = ''.join(ch * 2 for ch in h) if len(h) == 3 else h
        return '#%02X%02X%02X' % _light_rgb(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    m = _RGB.match(c)
    if m:
        r, g, b = _light_rgb(float(m.group(1)), float(m.group(2)), float(m.group(3)))
        return f'rgb({r},{g},{b})' if m.group(4) is None else f'rgba({r},{g},{b},{m.group(4)})'
    if c.lower() in _NAMED:
        return '#%02X%02X%02X' % _light_rgb(*_NAMED[c.lower()])
    return color


def _recolor(obj, in_color=False):
    """Copy a figure or layout dict with every colour replaced by its light partner.

    Only values under a key whose name contains 'color' (color, bgcolor, fillcolor, gridcolor, colorway, colorscale...)
    are touched, so a trace named 'white' or a title that happens to read '#1' stays as it is.
    """
    if isinstance(obj, dict):
        return {k: _recolor(v, in_color or 'color' in str(k).lower()) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_recolor(v, in_color) for v in obj]
    if hasattr(obj, 'tolist') and getattr(getattr(obj, 'dtype', None), 'kind', '') in 'OUS':   # a numpy array of strings
        return [_recolor(v, in_color) for v in obj.tolist()]
    return light_color(obj) if in_color else obj


def light(fig):
    """A light-theme copy of a figure drawn in the dark theme: paper background, ink text, deeper line colours.

    Every colour in the figure goes through light_color(); the data, axes, titles and sizes are unchanged, and the
    original figure is not modified. Call it once, on a dark-theme figure: func_lib.light(fig).show().
    """
    d = fig.to_plotly_json()
    d.get('layout', {}).pop('template', None)
    out = go.Figure(_recolor(d))
    out.update_layout(template='plotly_white+quant_light')
    return out


BG_LIGHT = light_color(BG)                                   # '#F7F6F6'
PALETTE_LIGHT = [light_color(c) for c in PALETTE]            # ['#0081A6', '#B76A3B', '#269375', '#916300', '#AA5CEC', '#B65900', '#5A8536']
UP_LIGHT, DOWN_LIGHT, NEUTRAL_LIGHT = light_color(UP), light_color(DOWN), light_color(NEUTRAL)   # '#269375', '#E72C35', '#5E697D'

set_plotly_theme()   # applied on import so every func_lib chart is themed


def subtitled(title, subtitle):
    """A chart title with a smaller subtitle line underneath, e.g. title=subtitled('GBM edge', 'value / price − 1').

    Plotly can't wrap a long title, so in a narrow window it gets cut off. Keep the headline short
    and put the detail (parameters, dates, how to read the chart) in the subtitle.
    """
    return dict(text=title, subtitle=dict(text=subtitle))


def has_subtitle(title):
    return isinstance(title, dict) and bool(title.get('subtitle', {}).get('text'))


def _rgba(hex_color, alpha):
    h = hex_color.lstrip('#')
    return f'rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})'
