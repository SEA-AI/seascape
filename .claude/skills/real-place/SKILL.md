---
name: real-place
description: >-
  Suggests how to rebuild a real harbour, coast or skyline in seascape from open map data and match it to a photo, and what tends to go wrong. Use when a render should look like a place that exists, such as "do Portsmouth" or "our test site from the water". Random coasts are the scenario's `[[land]]` table; staging boats and cameras is `new-scenario`'s.
---

# A real place

Suggestions, not a recipe: skip what the picture doesn't need. A camera at sea sees a skyline and one row of waterfront, so most of a town never earns its detail.

## A way through

1. **Find a photo from the water first.** It decides what matters and is what the render gets judged against. [Geograph](https://www.geograph.org.uk) (Britain and Ireland) and Wikimedia Commons carry positions and open licences. Prefer a long lens and a few landmarks far apart in depth.
2. **Recover its camera.** Take the pixel columns of four or more landmarks and their map positions, and solve for position, heading and focal length by least squares. One landmark of known height pins the scale. Residuals of a few pixels mean the match is right; tens usually mean a landmark is the wrong building.
3. **Fetch the map.** Footprints, shoreline, piers and walls from OpenStreetMap; hills from Copernicus DEM; ground colour from Sentinel-2. National laser scans give real roof heights where a country publishes them, as [England](https://environment.data.gov.uk/survey) does.
4. **Get heights from the photo where the map has none.** With the camera solved, a roof's row gives its height: `eye_m + (horizon_row - row) / focal_px * range_m`, less `earth.sea_z_m` there, which is negative. Check it on a building of known height.
5. **Make it meshes.** Extrude footprints, pitch the small roofs, and model by hand only the two or three landmarks people know the place by. `[[land]]` grows random islands and takes no meshes, so a script of your own can stand in for `add_land` in `scene.build`; there the haze reaches your materials too.
6. **Render early, photo above render, same crop.** The largest mismatch picks the next job.

## Gotchas

- **Boats can stand in your town.** The check for hulls aground reads `scenario.land`, not your meshes.
- **Grid north isn't true north.** National grids turn away from it by up to a few degrees. Fit the camera in the same coordinates the meshes use.
- **Map heights aren't heights over the sea.** They start at a national datum, and the tide moves the waterline and how much beach shows.
- **Thousands of trees can fill the memory.** Put materials on the tree's mesh, not on each object, so Cycles shares one copy.
- **White paint blows out.** Real white facades reflect well under 1; a tower that glows is too bright, not badly exposed.
- **A hot funnel sprinkles the sea with specks in LWIR.** They are its reflection, undersampled: raise `outputs.samples.ir`.
- **Thermal shows what colour hides.** Walls with one material read as one flat grey. Vary absorptance per building and give windows the `glass` zone.
- **Free servers push back.** Ask for small tiles one after another. On a 429, wait; don't go around it.
- **Names are readable.** Ferries carry their company's in photos and in textures; keep them out of this public repo.
- **Licences travel with the data.** OpenStreetMap is ODbL, and photos often CC BY-SA: credit them beside the picture. Keep downloads and meshes out of git.
