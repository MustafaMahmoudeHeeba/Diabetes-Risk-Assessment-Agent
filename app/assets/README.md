# assets/

Optional static files for the GUI (logo, images).

The logo mark, hero line and feature icons are generated in code (`components/icons.py`) as inline SVG,
so this folder is intentionally empty and the GUI needs no image files to run.

To use your own logo, drop `logo.svg` or `logo.png` here and load it in `components/sidebar.py` (`_brand()`),
for example with `st.image("assets/logo.png", width=40)`.
