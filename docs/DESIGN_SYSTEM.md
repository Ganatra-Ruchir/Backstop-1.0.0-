# Backstop — Champagne & Burgundy design system

Approved direction: Champagne & Burgundy. Created December 1, 2026. Applies to Backstop only; do not reuse the palette by default on unrelated projects. This file is a persistent review contract, not a claim of completed visual QA.

## Evidence and research scope

50 distinct website examples screened through design editorial descriptions and CSS Design Awards individual award records. This is an inspiration corpus, not an objective ranking of the world's best sites, not a live interactive audit of all 50, and not evidence of performance or accessibility compliance on those sites. The short prompts below are our proposed design applications. Do not copy their assets, proprietary code or brand identities.

### Colorlib — curated animated website examples
Source: https://colorlib.com/wp/animation-websites/

| # | Reference | Backstop design prompt |
|---:|---|---|
| 1 | Les Animals | Mood-setting motion |
| 2 | Castor & Pollux | Asymmetric composition |
| 3 | 1Minus1 | Hover and scroll feedback |
| 4 | Brain Bakery | Hero content hierarchy |
| 5 | Bubka | Interactive first impression |
| 6 | James Warner | Responsive identity mark |
| 7 | Louis Ansa | Editorial restraint |
| 8 | Waaark | Understandable navigation |
| 9 | Rino-Pelle | Luxury visual pacing |
| 10 | Suso | Geometry as a brand device |
| 11 | Polygon Design | Purposeful material presentation |
| 12 | Chartipedia | Data-focused narrative |
| 13 | Dog Studio | One dimensional focal object |
| 14 | Lusion | Interactive depth |
| 15 | Lando Norris | Brand-specific motion language |
| 16 | Bruno Simon | Navigation with a spatial metaphor |
| 17 | Buzzworthy Studio | Selective color emphasis |
| 18 | Deed Delivery | Warm immersive art direction |
| 19 | Active Theory | Coherent transitions |
| 20 | Resn | Responsive details |

### DesignRush — additional examples, duplicates removed
Source: https://www.designrush.com/best-designs/websites/trends/best-animated-websites

| # | Reference | Backstop design prompt |
|---:|---|---|
| 21 | Wimpy Kid | A recognizable motion metaphor |
| 22 | QuadAngles | Intentional contrast |
| 23 | Ockom | Security-related visual motifs |
| 24 | The Quake | Motion that explains a concept |
| 25 | Poppr | Selective spatial layering |
| 26 | Roger Junior | Tactile interaction |
| 27 | Wildcatter | Expressive typography |

### CSS Design Awards — individual award records

| # | Reference | Backstop design prompt |
|---:|---|---|
| 28 | [Motiondeep](https://cssdesignawards.com/sites/motiondeep/49758/) | Restrained immersive introduction |
| 29 | [Orchestrated](https://cssdesignawards.com/sites/orchestrated/50618/) | Interaction-responsive atmosphere |
| 30 | [Where Worlds Take Shape](https://www.cssdesignawards.com/sites/where-worlds-take-shape/48947/) | Spatial exploration |
| 31 | [FUTURE HUMAN](https://cssdesignawards.com/sites/future-human/50343/) | Dimensional presentation |
| 32 | [Light in the Darkness](https://www.cssdesignawards.com/sites/light-in-the-darkness/48355/) | Light and color as narrative |
| 33 | [Noomo Labs](https://www.cssdesignawards.com/sites/noomo-labs/45737/) | Integrated interactive art direction |
| 34 | [The Silly Bunny](https://www.cssdesignawards.com/sites/the-silly-bunny/42969/) | Coherent illustrative world |
| 35 | [100 Lost Species](https://www.cssdesignawards.com/sites/100-lost-species/49386) | Time as a narrative device |
| 36 | [Immersive Garden](https://www.cssdesignawards.com/sites/immersive-garden/46787/) | Consistent experiential identity |
| 37 | [Fates](https://www.cssdesignawards.com/sites/fates/42674/) | Narrative-led experience |
| 38 | [The Power of Storytelling](https://www.cssdesignawards.com/sites/the-power-of-storytelling/49404/) | Scene transitions with a narrative role |
| 39 | [EddyOS](https://www.cssdesignawards.com/sites/eddyos-eddy-naboulet/50204/) | Interface-native metaphor |
| 40 | [A24](https://www.cssdesignawards.com/sites/a24/50165/) | Typography-led motion reference |
| 41 | [Arc Marumo](https://www.cssdesignawards.com/sites/arc-marumo/50292/) | Scroll-motion reference |
| 42 | [FANDOM](https://www.cssdesignawards.com/sites/fandom/48760/) | Color and motion reference |
| 43 | [Curaffy](https://www.cssdesignawards.com/sites/curaffy/47377/) | Minimal gallery reference |
| 44 | [Vizcom](https://www.cssdesignawards.com/sites/vizcom/48900/) | Illustration and motion reference |
| 45 | [The State of the Gallery](https://www.cssdesignawards.com/sites/the-state-of-the-gallery/50016/) | One-page spatial reference |
| 46 | [The Spark](https://www.cssdesignawards.com/sites/the-spark/48435/) | Immersive narrative reference |
| 47 | [The Ride](https://www.cssdesignawards.com/sites/the-ride/50163) | Minimal typographic reference |

### Creative Bloq — parallax references
Source: https://www.creativebloq.com/web-design/parallax-scrolling-1131762

| # | Reference | Backstop design prompt |
|---:|---|---|
| 48 | PORSCHEvolution | Chronological progression |
| 49 | Canals | Editorial storytelling with depth |
| 50 | Firewatch | Contain spatial effects to a focal area |

## Synthesis: what to implement and what to avoid

- Make the experience tell the model's actual story: evaluation period, fixed model, held-out evidence, human-review economics and limitations.
- Use a single focal, dimensional narrative scene; let the analytical cards stay flat and calm. The evaluation timeline is a useful interactive diagram, not a fake transaction stream.
- Establish visual hierarchy before adding animation; use the contrast between champagne surfaces and a burgundy hero focal panel.
- Keep navigation direct, scroll native, readable content visible without JavaScript, interactions keyboard accessible. No artificial loading screen, cursor replacement, scroll hijacking, autoplay sound, decorative moving numbers, spinning KPI counters or unrelated 3D objects.
- Use CSS/SVG and small event handlers before considering heavier rendering dependencies. Do not claim runtime or performance validation until measured.

## Color ownership

| Token | Hex | Purpose |
|---|---|---|
| Background | #F3E9E4 | Main canvas and neutral spacing |
| Surface | #FFF9F6 | Most cards, tables, controls |
| Ink | #481C30 | Headlines, body emphasis, focal dark panels |
| Primary | #922B50 | Primary CTA, selected controls, active nav, key data series, focus |
| Rose | #C69AAE | Decorative details, patterns, subtle borders |
| Muted text | #765660 | Secondary text on light surfaces |
| Decorative border | #C69AAE55 | One-pixel nonessential separation only |
| Control border | #9D7485 | Unselected interactive control boundaries |
| Selected tint | #F1DFE6 | Hover and active navigation backgrounds |
| On dark | #FFF9F6 | Text on burgundy surfaces |
| On dark secondary | #F1DCE3 | Secondary labels on dark surfaces |
| Success | #2F624B | Detected fraud, positive modeled savings; never global brand accent |
| Warning | #87501A | False alarms or limitations |
| Danger | #A1323C | Missed fraud/errors |

Aim for roughly 70% neutral surfaces / 20% deep tones / 10% accents as a composition heuristic, not a measured area requirement. Do not paint every card burgundy. The hero's dark evidence area and one featured KPI are the focal surfaces. Use one primary CTA style. Normal cards stay light; reserve semantic status hues for outcomes and label them in text. Avoid relying on hue alone.

### Contrast spot checks (WCAG relative luminance formula)

| Pair | Ratio |
|---|---:|
| Deep ink / champagne | 11.85:1 |
| Wine / champagne | 6.55:1 |
| Muted / porcelain | 6.16:1 |
| Muted / champagne | 5.38:1 |
| Porcelain / wine | 7.50:1 |
| Control / porcelain | 3.82:1 |
| Control / champagne | 3.34:1 |
| Porcelain / dark panel | 13.56:1 |
| Dark secondary / dark gradient | 8.54:1 |
| Success / success tint | 6.09:1 |
| Warning / warning tint | 5.61:1 |
| Danger / danger tint | 5.63:1 |

Target 4.5:1 for normal text, 3:1 for large text and required non-text boundaries. These are solid-token samples, not a complete conformance evaluation; gradients, alpha layers and states need rendered review.

## Composition, components, typography

- Three families maximum: Georgia editorial display, system sans UI/body, system mono for technical identifiers. No custom font downloads.
- Keep KPIs before detailed charts; align edges and data labels. Use compact 8–12px grid gaps, consistent 10–16px corner radii, light card shadows. Never add empty height solely to match a taller neighbor.
- One primary button is solid mulberry. Secondary controls use porcelain with a visible boundary. Hover is a subtle tint/short transition; pressed state has an additional visual cue and programmatic aria-pressed.
- Decorative dividers may use rose at roughly one-third alpha; actual interactive boundaries and focus indicators must meet contrast targets. Do not use translucent borders for essential state cues.
- Neutral data comparison colors remain subordinate to the selected series. Start quantitative bars at zero, directly label values, keep historical vs live distinctions and all published values exact.

## Motion and accessibility

- Microinteraction around 120–180ms; panel state around 240–360ms; one finite introduction around 550–650ms. Use ease-out and short distances.
- Pointer lighting inside the hero only, not across the whole page. No continuous animation loops. Prefer transform/opacity; do not animate chart scales or make content depend on hover.
- Evaluation phase selector changes the explanatory detail and chart emphasis. Capacity controls update only published historical aggregates.
- Respect prefers-reduced-motion in CSS and JS, keep visible focus, maintain native keyboard controls and 44px target sizing for primary interactive controls. Do not claim all WCAG success criteria are satisfied without auditing.
- References: https://www.w3.org/TR/WCAG22/ ; https://www.w3.org/WAI/WCAG22/Understanding/non-text-contrast ; https://www.w3.org/WAI/WCAG22/Understanding/animation-from-interactions .

## Release checklist

Verify exact commit, browser widths 320/390/768/1024/1440, no horizontal overflow, keyboard and touch, every state, selected colors and contrast, preserved manifest data, zero external requests, no public model/API, reduced motion. Obtain rendered screenshots for visual QA. Publish only web/ with index.html at root, check hosted root returns HTTP 200 and protected paths return 404. Do not replace the production domain on a broken or unverified deployment. Do not retry a quota-limited build or purchase capacity without explicit authorization.


## Follow-up research and implementation, 1 December 2026

Additional corroborating references: https://colorlib.com/wp/interactive-websites/ (interactive composition); https://dappasol.com/guides/immersive-website-examples/ (indexed summary only, full article unavailable); https://web.dev/articles/animations-guide (compositor-friendly motion). The 50-example corpus above is a qualitative study, not a ranking or live visual test of every site. The design lessons are adaptation prompts, not verbatim descriptions or verified present-day behavior.

New interactive savings comparison uses all five published aggregate evaluation points, a zero-based proportional height, explicit euro values, muted rose for unselected bars, wine plus selected tint and underline for the selected bar. Selecting a chart bar or capacity button synchronizes both controls and the detail panel. The selected bar briefly changes opacity (360ms, reduced motion disables it); values and scale stay fixed. Every interactive bar is a native button with an accessible label and aria-pressed. No data is fabricated, no external runtime requests are added.

For all other eligible projects, transfer color ownership, contrast checks, spacing, component roles, motion timing, accessible feedback, and release verification. Do not transfer Backstop's palette or make every site look alike. Choose visual identity from each product's purpose.
