"""Toolbar icons of the Figures tab, added to the program's icon table
(:data:`openstereo.gui.icons.SVG`) when the tab is made."""
from openstereo.gui.icons import _F, _S, SVG

ICONS = {
    # figures: a page with a plus
    "fig_new": f'<path d="M6 3 L14 3 L18 7 L18 21 L6 21 Z" {_S}/><line x1="12" y1="10" x2="12" y2="17" {_S}/>'
               f'<line x1="8.5" y1="13.5" x2="15.5" y2="13.5" {_S}/>',
    # delete a figure: a page with a cross
    "fig_delete": f'<path d="M6 3 L14 3 L18 7 L18 21 L6 21 Z" {_S}/><line x1="9" y1="11" x2="15" y2="17" {_S}/>'
                  f'<line x1="15" y1="11" x2="9" y2="17" {_S}/>',
    # add the stereonet: a net with poles
    "add_net": f'<circle cx="12" cy="12" r="8.5" {_S}/><circle cx="9" cy="8.5" r="1.2" {_F}/>'
               f'<circle cx="14.5" cy="10" r="1.2" {_F}/><circle cx="10.5" cy="15" r="1.2" {_F}/>'
               f'<circle cx="15.5" cy="15.5" r="1.2" {_F}/>',
    # add the rose diagram: petals
    "add_rose": f'<path d="M12 12 L9 3.5 Q12 2.5 15 3.5 Z" {_S}/><path d="M12 12 L19.5 8 Q21 11 20 14 Z" {_S}/>'
                f'<path d="M12 12 L9 20.5 Q12 21.5 15 20.5 Z" {_S}/><path d="M12 12 L4.5 16 Q3 13 4 10 Z" {_S}/>',
    # add the fabric diagrams: the Vollmer triangle with a point
    "add_fabric": f'<path d="M12 3.5 L21 19.5 L3 19.5 Z" {_S}/><circle cx="10" cy="14" r="1.6" {_F}/>',
    # add the 3D view: a sphere with its equator
    "add_3d": f'<circle cx="12" cy="12" r="8.5" {_S}/><ellipse cx="12" cy="12" rx="8.5" ry="3" {_S}/>',
    # add a key: swatches and lines of a legend
    "add_key": f'<rect x="4" y="5" width="4" height="4" {_F}/><line x1="11" y1="7" x2="20" y2="7" {_S}/>'
               f'<circle cx="6" cy="13" r="1.8" {_F}/><line x1="11" y1="13" x2="20" y2="13" {_S}/>'
               f'<line x1="4" y1="19" x2="8" y2="19" {_S}/><line x1="11" y1="19" x2="17" y2="19" {_S}/>',
    # add a text frame: a T
    "add_text": f'<path d="M5 6 L5 4 L19 4 L19 6 M12 4 L12 20 M9 20 L15 20" {_S}/>',
    # add a caption: lines of text under a frame
    "add_caption": f'<rect x="4" y="3" width="16" height="10" {_S}/><line x1="4" y1="16.5" x2="20" y2="16.5" {_S}/>'
                   f'<line x1="4" y1="20" x2="14" y2="20" {_S}/>',
    # panel letters: (a)
    "letters": f'<path d="M7 4 Q3 12 7 20 M17 4 Q21 12 17 20" {_S}/><circle cx="11.6" cy="13.5" r="2.6" {_S}/>'
               f'<line x1="14.2" y1="10.5" x2="14.2" y2="16.5" {_S}/>',
    # more plots: a small chart with a plus
    "add_plot": f'<path d="M4 20 L4 4 M4 20 L20 20" {_S}/><path d="M7 16 L11 11 L14 13 L18 7" {_S}/>'
                f'<line x1="17" y1="2.5" x2="17" y2="7.5" {_S}/><line x1="14.5" y1="5" x2="19.5" y2="5" {_S}/>',
    # a table: rules and columns
    "add_table": f'<line x1="3" y1="5" x2="21" y2="5" {_S}/><line x1="3" y1="9" x2="21" y2="9" {_S}/>'
                 f'<line x1="3" y1="19" x2="21" y2="19" {_S}/><line x1="5" y1="13" x2="9" y2="13" {_S}/>'
                 f'<line x1="12" y1="13" x2="19" y2="13" {_S}/><line x1="5" y1="16" x2="9" y2="16" {_S}/>'
                 f'<line x1="12" y1="16" x2="19" y2="16" {_S}/>',
    # an image: a frame with a mountain and the sun
    "add_image": f'<rect x="3" y="4.5" width="18" height="15" rx="1.5" {_S}/><path d="M3.5 17 L9 11 L13 15 '
                 f'L15.5 12.5 L20.5 17" {_S}/><circle cx="16" cy="8.5" r="1.6" {_F}/>',
    # arrange: frames aligned on a line
    "arrange": f'<line x1="4" y1="3" x2="4" y2="21" {_S}/><rect x="6.5" y="5" width="12" height="5" {_S}/>'
               f'<rect x="6.5" y="13" width="7" height="6" {_S}/>',
    # small multiples: a grid of nets
    "multiples": f'<circle cx="7" cy="7" r="4" {_S}/><circle cx="17" cy="7" r="4" {_S}/>'
                 f'<circle cx="7" cy="17" r="4" {_S}/><circle cx="17" cy="17" r="4" {_S}/>',
    # a map: a folded map with two small nets
    "add_map": f'<path d="M3 6 L9 4 L15 6 L21 4 L21 18 L15 20 L9 18 L3 20 Z" {_S}/>'
               f'<circle cx="8" cy="10" r="2.4" {_S}/><circle cx="15.5" cy="13" r="2.4" {_S}/>',
    # check: a tick in a circle
    "check": f'<circle cx="12" cy="12" r="9" {_S}/><path d="M7.5 12.5 L10.5 15.5 L16.5 8.5" {_S}/>',
    # fit the page in the window: four corners
    "zoom_fit": f'<path d="M4 9 L4 4 L9 4 M15 4 L20 4 L20 9 M20 15 L20 20 L15 20 M9 20 L4 20 L4 15" {_S}/>',
}


def install() -> None:
    for name, body in ICONS.items():
        SVG.setdefault(name, body)
