# Backstop Risk Research Studio

This is an independent, public, static research interface. It does not load the model binary, call the scoring API, collect card data or connect to a payment provider. No transactions are approved or declined.

## Run
From the repository root:

```sh
python -m http.server 8000 --directory web
```

Open http://localhost:8000/. No JavaScript package installation or network dependency is required.

## Design and evidence contract

- Champagne canvas, porcelain cards, deep burgundy focal panels, mulberry actions and rose decorative borders. Green, amber and red are reserved for labeled semantic outcomes. Three system font families maximum. Compact four-KPI overview, horizontal navigation and responsive cards. See [the permanent design system and 50-reference ledger](../docs/DESIGN_SYSTEM.md).
- The temporal split is an interactive historical schematic with two keyboard-accessible evaluation-phase controls, not an animated feed. Finite entrance motion and pointer lighting are disabled under reduced-motion preferences.
- Historical evaluation values originate from artifacts/models/20260906-212200/manifest.json; the comparison of split strategies and alternative capacity points is transcribed from README.md. No estimates of live activity are invented.
- The cost values are modeled savings, not recovered cash. The fixed operating point is distinct from the budget-based ranking metric.
- The public interface is read-only. A private analyst interface would require separately tested authentication, authorization, request limits, audit and data-handling controls, and a verified model runtime.
- Serve only the web directory on a static host. Do not publish the model, training data or API as part of this website deployment.
- Source attribution: ULB/Worldline dataset; see the project model card and evaluation protocol. Not intended for live bank use.

## Release gates
Run the manifest/markup contract tests and browser checks. Review 320px, 390px, 768px and 1440px layouts, keyboard selection, all historical capacity choices, real-zero handling, no external requests during interaction, and reduced-motion behavior. Static tests alone do not establish rendered visual quality.
