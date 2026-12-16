# EGM08-REDNAP geoid

`es_ign_egm08-rednap.tif`: EGM08-REDNAP geoid model of the Spanish National Geographic Institute (IGN) for mainland Spain and the Balearic Islands, in the GeoTIFF version distributed by [PROJ-data](https://github.com/OSGeo/PROJ-data) (ETRS89 → REDNAP heights, Alicante datum). Licence CC BY 4.0, © Instituto Geográfico Nacional.

`swot.py` uses it to store, besides the EGM2008 elevation, the REDNAP elevation of each SWOT pass (`elevation_rednap_m`): REDNAP elevation = SWOT ellipsoidal height − tides − EGM08-REDNAP undulation.
