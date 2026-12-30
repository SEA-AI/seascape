---
name: real-place
description: >-
  Suggests how to rebuild a real harbour, coast or skyline in seascape from open map data and match it to a photo, and what tends to go wrong. Use when a render should look like a place that exists, such as "do Portsmouth" or "our test site from the water". Made-up coasts are the scenario's `[[land]]` table; staging boats and cameras is `new-scenario`'s.
---

# A real place

Suggestions, not a recipe: skip what the picture doesn't need. A camera at sea sees a skyline and one row of waterfront, so most of a town never earns its detail.

## A way through

1. **Find a photo from the water first.** It decides what matters and is what the render gets judged against. [Geograph](https://www.geograph.org.uk) (Britain and Ireland) and Wikimedia Commons carry positions and open licences. Prefer a long lens and a few landmarks far apart in depth.
2. **Recover its camera.** Take the pixel columns of about six landmarks and their map positions, and solve for position, heading and focal length by least squares. Four columns fit anything exactly; the rest are the check. Tens of pixels left over usually mean a landmark is the wrong building. Under a long lens, add the pixel height of one whose real height you know: the columns alone barely hold the distance.
3. **Fetch the map.** `seascape assets survey` maps a 6 km square of any coast and its hills, and `place.coast` draws it. For more than that: footprints, shoreline, piers and walls from OpenStreetMap; hills from Copernicus DEM, a surface that already includes trees and roofs; ground colour from Sentinel-2. National laser scans give real roof heights where a country publishes them, as [England](https://environment.data.gov.uk/survey) does.
4. **Get heights from the photo where the map has none.** With the camera solved, a roof's row gives its top's height over the sea, not over its street: `eye_m + (level_row - row) / focal_px * range_m`, less `earth.sea_z_m` there, which is negative. Under a wide lens, `range_m` is the distance along the camera's axis. `level_row` is where level falls, above the sea horizon by its dip; waterlines at two known ranges give it and the eye's height. Check it on a building of known height.
5. **Make it meshes.** Extrude footprints, pitch the small roofs, and model by hand only the two or three landmarks people know the place by. Each vertex sits at its height over the sea plus `earth.sea_z_m` there, or the far shore floats. `[[land]]` grows random islands and takes no meshes. A script of your own can replace `seascape.blender.scene.add_land`: return each summit's height, which sets the far clip, and the haze reaches your materials as it does the hulls'.
6. **Render early, photo above render, same crop.** The largest mismatch picks the next job.

## Gotchas

- **Boats can stand in your town.** The check for hulls aground reads `scenario.land`, not your meshes.
- **Grid north isn't true north.** National grids turn away from it by up to a few degrees. Fit the camera in the same coordinates the meshes use.
- **Map heights aren't heights over the sea.** They start at a national datum, and the tide moves the waterline and how much beach shows.
- **Thousands of trees can fill the memory.** Put materials on the tree's mesh, not on each object, so Cycles shares one copy.
- **White paint blows out.** Real white facades reflect well under 1; lower the paint before the exposure.
- **A hot funnel sprinkles the sea with specks in LWIR.** They are its reflection, undersampled: raise `outputs.samples.ir`.
- **Thermal shows what colour hides.** Walls with one material read as one flat grey. Vary solar absorptance per building, which only shows in sun, and give windows the `glass` zone.
- **Free servers push back.** Ask for small tiles one after another. On a 429, wait; don't go around it.
- **Names are readable.** Ferries carry their company's in photos and in textures; keep them out of this public repo.
- **Licences travel with the data.** OpenStreetMap is ODbL, and photos often CC BY-SA: credit them beside the picture. Keep downloads and meshes out of git.
