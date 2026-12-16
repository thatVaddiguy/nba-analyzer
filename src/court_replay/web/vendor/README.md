# Vendored front-end assets

Shipped as static files (no CDN, no build step) so the app works offline.

| Asset | Source | Version | Licence |
|---|---|---|---|
| `inter/InterVariable.woff2` | npm `@fontsource-variable/inter`, `files/inter-latin-wght-normal.woff2` (Latin subset, weights 100–900) | 5.3.2 | SIL OFL 1.1 (`inter/LICENSE`) |
| `icons.svg` | npm `lucide-static`, `icons/*.svg`, only the icons listed in `icons.txt` | 1.92.0 | ISC (`lucide/LICENSE`) |

The `@font-face` rule is at the top of `../style.css` (family name `Inter`, which
the canvas drawing code also uses).

To add or remove an icon, edit `icons.txt` and regenerate the sprite:

    npm install --prefix /tmp/lucide lucide-static
    python scripts/build_icons.py /tmp/lucide/node_modules/lucide-static/icons

Use it from JavaScript with `icon('name')` from `js/util.js`.
