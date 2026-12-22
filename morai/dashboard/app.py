"""
Building plotly dashboard.

Builds plotly pages with call backs. There are 3 options the user has for running code.
1. Local running
2. Docker running
3. CLI running

To run locally:
1. cd into directory with app.py
2. run plotly dashboard - `python app.py`

The ascii text is generated using https://patorjk.com/software/taag/
with "standard font"
"""

import dash_bootstrap_components as dbc
import dash_extensions.enrich as dash
import dash_mantine_components as dmc
from dash_extensions.enrich import DashProxy, ServersideOutputTransform, dcc, html

from morai import __version__
from morai.dashboard.components import common_build
from morai.utils import custom_logger

#      _    ____  ____
#     / \  |  _ \|  _ \
#    / _ \ | |_) | |_) |
#   / ___ \|  __/|  __/
#  /_/   \_\_|   |_|

dbc_css = "https://cdn.jsdelivr.net/gh/AnnMarieW/dash-bootstrap-templates/dbc.min.css"

app = DashProxy(
    __name__,
    use_pages=True,
    external_stylesheets=[
        # "https://codepen.io/chriddyp/pen/bWLwgP.css",
        dbc_css,
        dbc.themes.FLATLY,
        "https://use.fontawesome.com/releases/v5.15.4/css/all.css",
    ],
    transforms=[ServersideOutputTransform()],
)
server = app.server
app.config.suppress_callback_exceptions = True

app.title = "Morai Dashboard"
app._favicon = "morai_logo.ico"
# adding shortcut icons
app.index_string = """
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        <link rel="manifest" href="/assets/manifest.json">
        {%favicon%}
        {%css%}
    </head>
    <body>
        <noscript>
            <h1>Morai - Actuarial Mortality Analytics</h1>
            <p>Dashboard for the open-source morai Python library: mortality and
            long-term care experience studies, statistical modeling, credibility
            analysis, and mortality rate tables.
            Source: <a href="https://github.com/jkoestner/morai">github.com/jkoestner/morai</a></p>
        </noscript>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
"""

# creating the navbar
page_links = [
    dbc.NavItem(dbc.NavLink(page["name"], href=page["relative_path"]))
    for page in dash.page_registry.values()
    if not page.get("hidden", False)
]

navbar = dbc.Navbar(
    dbc.Container(
        [
            dbc.Row(
                [
                    dbc.Col(
                        html.Img(
                            src=app.get_asset_url("morai_logo.ico"), height="40px"
                        ),
                        width="auto",
                    ),
                    dbc.Col(
                        [
                            dbc.NavbarBrand("morai", className="ms-3 fs-3"),
                            dbc.NavLink(
                                html.Img(
                                    src=app.get_asset_url("github-mark-white.png"),
                                    height="20px",
                                ),
                                href="https://github.com/jkoestner/morai",
                                target="_blank",
                                className="ms-2",
                            ),
                            html.Span(
                                f"v{__version__}",
                                title="morai version",
                                className="ms-2 small text-white-50",
                            ),
                        ],
                        style={
                            "display": "flex",
                            "alignItems": "center",
                        },
                        width="auto",
                    ),
                    dbc.Col(
                        dbc.NavbarToggler(id="navbar-toggler", n_clicks=0),
                        width="auto",
                        className="ms-auto",
                    ),
                ],
                align="center",
                className="g-0 w-100",
            ),
            dbc.Row(
                dbc.Collapse(
                    dbc.Nav(
                        page_links,
                        className="ms-auto",
                        navbar=True,
                    ),
                    id="navbar-collapse",
                    is_open=False,
                    navbar=True,
                ),
                align="center",
                className="w-100",
            ),
        ],
        fluid=True,
    ),
    color="primary",
    dark=True,
    sticky="top",
)

app.layout = dmc.MantineProvider(
    html.Div(
        [
            dcc.Store(id="store-config", storage_type="session"),
            dcc.Store(id="store-dataset", storage_type="session"),
            dcc.Location(id="url", refresh=False),
            navbar,
            dash.page_container,
        ]
    )
)

common_build.register_export_callback(app)
common_build.register_filter_callbacks(app)


# Navbar toggle callback
@app.callback(
    dash.Output("navbar-collapse", "is_open"),
    [dash.Input("navbar-toggler", "n_clicks")],
    [dash.State("navbar-collapse", "is_open")],
)
def toggle_navbar_collapse(n: int, is_open: bool) -> bool:
    """Toggle the navbar collapse on mobile."""
    if n:
        return not is_open
    return is_open


if __name__ == "__main__":
    custom_logger.set_log_level("DEBUG", module_prefix="pages")
    # debug mode enables the Werkzeug debugger, so only bind to localhost
    app.run(debug=True, host="127.0.0.1")
