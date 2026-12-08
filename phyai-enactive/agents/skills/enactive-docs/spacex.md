---
name: enactive-docs-spacex
description: Style Enactive MkDocs pages, typography, navigation, tables and figure captions using the SpaceX-inspired D-DIN visual language. Use for docs-site design and visual review.
---

# Enactive documentation visual design

Start with the existing Material theme and render a real article. A table with full Model YAML names, mixed Chinese and Latin text, and a measured plot makes a useful specimen. The SpaceX visual reference specifies black and white surfaces, D-DIN display typography, and sparse rules. Adapt the scale to reading technical documentation. [SpaceX design reference](references/spacex-design.md) · [Frontend design review method](references/frontend-design.md)

- Set the Latin text face in `docs/assets/stylesheets/fonts.css`. Use the two locally bundled D-DIN weights, the configured CJK system fonts for Chinese, and the code font for identifiers. Preserve the case of file names, CLI flags and scientific notation.
- Adjust the two palettes, navigation, article hierarchy and table styling in `docs/assets/stylesheets/mission-control.css`. Keep links identifiable through underlines and focus outlines. Review both themes.
- Caption an experimental figure with the comparison, units and sample or topology. Keep the original plot colors and legend together. In tables, align numeric columns and let long file names wrap or scroll within the table on a phone.
- Build with `uv run --only-group docs python docs/serve.py build --strict`. Check the rendered article at wide and narrow widths, keyboard focus, local font loading and at least one figure at its available reading width.

The bundled design analysis is VoltAgent's community interpretation, MIT, pinned to `fcc70284932276d085f01ef9f83edde90b1258cb`. The accompanying design skill comes from Anthropic, Apache-2.0, pinned to `e4bb5d960d87126ff3b3a8af1a104b7db67560ba`. Datto's original D-DIN font files and OFL 1.1 license are in `docs/assets/fonts/d-din/`. [VoltAgent source](https://github.com/VoltAgent/awesome-design-md/blob/fcc70284932276d085f01ef9f83edde90b1258cb/design-md/spacex/DESIGN.md) · [Anthropic source](https://github.com/anthropics/skills/tree/e4bb5d960d87126ff3b3a8af1a104b7db67560ba/skills/frontend-design) · [D-DIN distribution](https://www.fontsquirrel.com/fonts/d-din)
