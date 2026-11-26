# SOSDaR24 dataset statistics

| metric | value |
|---|---|
| scenes | 100 |
| frames (total) | 12000 |
| files on disk – tele15 | 12000 |
| files on disk – pandar64 | 12000 |
| files on disk – camera | 12000 |
| frames per scene (min / mean / max) | 100 / 120.0 / 140 |
| simulated duration | 595.0 s |
| distance travelled | 7.14 km |
| static / dynamic / dangerous objects | 98 / 161 / 198 |
| missing referenced files | 0 |
| scenes without .log | 001_dhaka_01_02_01, 002_dhaka_02_01_02, 003_dhaka_03_02_01, 004_dhaka_04_01_02, 005_dhaka_01_02_01, 006_dhaka_02_01_02, 007_dhaka_03_02_00, 008_dhaka_04_01_02, 009_dhaka_01_02_01, 010_dhaka_02_01_02, 011_dhaka_03_02_01, 012_dhaka_04_01_02, 013_dhaka_01_02_01, 014_dhaka_02_00_00, 015_dhaka_03_02_01, 016_dhaka_04_01_02, 017_dhaka_01_02_01, 018_dhaka_02_01_02, 019_dhaka_03_02_01, 020_dhaka_04_01_02, 021_station_05_01_02, 022_station_06_01_02, 023_station_07_01_02, 024_station_05_01_02, 025_station_06_01_02, 026_station_07_01_02, 027_station_05_01_02, 028_station_06_01_02, 029_station_07_01_02, 030_station_05_01_02, 031_station_06_01_02, 032_station_07_01_02, 033_station_05_00_00, 034_station_06_01_02, 035_station_07_01_02, 036_station_05_01_02, 037_crossing_08_00_03, 038_crossing_09_00_02, 039_crossing_10_01_03, 040_crossing_08_00_02, 041_crossing_09_00_03, 042_crossing_10_01_02, 043_crossing_08_00_03, 044_crossing_09_00_02, 045_crossing_10_00_02, 046_crossing_08_00_02, 047_crossing_09_00_03, 048_crossing_10_01_02, 049_crossing_08_00_03, 050_crossing_09_00_02, 051_crossing_10_01_03, 052_crossing_08_00_02, 053_crossing_09_00_03, 054_crossing_10_01_02, 055_crossing_08_00_03, 056_crossing_09_00_02, 057_bridge_11_00_01, 058_bridge_12_01_02, 059_bridge_13_00_02, 060_bridge_11_01_01, 061_bridge_12_00_02, 062_bridge_13_01_02, 063_bridge_11_00_01, 064_bridge_12_01_02, 065_bridge_13_00_02, 066_bridge_11_00_00, 067_bridge_12_00_02, 068_bridge_13_01_02, 069_bridge_11_00_01, 070_bridge_12_01_02, 071_junction_14_02_01, 072_junction_15_02_01, 073_junction_14_02_01, 074_junction_15_02_00, 075_junction_14_02_01, 076_junction_15_02_01, 077_junction_14_02_01, 078_junction_15_02_01, 079_junction_14_02_01, 080_junction_15_02_00, 081_junction_14_02_01, 082_junction_15_02_01, 083_junction_14_02_01, 084_junction_15_02_01, 085_floodplain_16_01_02, 086_floodplain_17_01_01, 087_floodplain_18_01_02, 088_floodplain_16_01_01, 089_floodplain_17_01_02, 090_floodplain_18_01_01, 091_floodplain_16_01_01, 092_floodplain_17_01_01, 093_floodplain_18_01_02, 094_floodplain_16_01_01, 095_floodplain_17_01_02, 096_floodplain_18_01_01, 097_floodplain_16_00_00, 098_floodplain_17_01_01, 099_floodplain_18_01_02, 100_floodplain_16_01_01 |
| scenes with missing rails in some frame | – |
| folder name ≠ annotated static/dynamic counts | – |

## Objects by type

| type | count |
|---|---|
| bus | 7 |
| car | 4 |
| cng | 6 |
| cow | 15 |
| easybike | 5 |
| fallen_tree | 17 |
| goat | 3 |
| handcart | 30 |
| motorcycle | 7 |
| parked_wagon | 14 |
| pedestrian | 64 |
| rickshaw | 12 |
| track_worker | 25 |
| truck | 5 |
| vendor_stall | 45 |

## Cuboid annotations per sensor (object-frames)

| sensor | boxes |
|---|---|
| pandar64 | 18218 |
| tele15 | 17386 |

## Pandar64 box distance histogram

| class | 0-25 m | 25-50 m | 50-75 m | 75-100 m | 100-125 m | 125-150 m | 150-200 m | 200-1000 m |
|---|---|---|---|---|---|---|---|---|
| bus | 218 | 291 | 113 | 0 | 0 | 0 | 0 | 0 |
| car | 150 | 167 | 9 | 0 | 0 | 0 | 0 | 0 |
| cng | 221 | 226 | 0 | 0 | 0 | 0 | 0 | 0 |
| cow | 557 | 537 | 99 | 0 | 0 | 0 | 0 | 0 |
| easybike | 187 | 151 | 0 | 0 | 0 | 0 | 0 | 0 |
| fallen_tree | 634 | 692 | 150 | 0 | 0 | 0 | 0 | 0 |
| goat | 114 | 117 | 0 | 0 | 0 | 0 | 0 | 0 |
| handcart | 1119 | 844 | 0 | 0 | 0 | 0 | 0 | 0 |
| motorcycle | 242 | 231 | 95 | 0 | 0 | 0 | 0 | 0 |
| parked_wagon | 518 | 504 | 0 | 0 | 0 | 0 | 0 | 0 |
| pedestrian | 2362 | 2108 | 116 | 0 | 0 | 0 | 0 | 0 |
| rickshaw | 377 | 493 | 101 | 0 | 0 | 0 | 0 | 0 |
| track_worker | 925 | 650 | 24 | 0 | 0 | 0 | 0 | 0 |
| truck | 186 | 173 | 0 | 0 | 0 | 0 | 0 | 0 |
| vendor_stall | 1669 | 818 | 30 | 0 | 0 | 0 | 0 | 0 |

## Scenes per path

| path | scenes |
|---|---|
| bridge_11 | 5 |
| bridge_12 | 5 |
| bridge_13 | 4 |
| crossing_08 | 7 |
| crossing_09 | 7 |
| crossing_10 | 6 |
| dhaka_01 | 5 |
| dhaka_02 | 5 |
| dhaka_03 | 5 |
| dhaka_04 | 5 |
| floodplain_16 | 6 |
| floodplain_17 | 5 |
| floodplain_18 | 5 |
| junction_14 | 7 |
| junction_15 | 7 |
| station_05 | 6 |
| station_06 | 5 |
| station_07 | 5 |

## LiDAR semantic tags (sampled frames)

### tele15 (≈11902 points/frame)

| tag | name | fraction |
|---|---|---|
| 0 | unlabeled | 7.8863% |
| 2 | sidewalk | 9.8278% |
| 3 | building | 16.8435% |
| 5 | fence | 0.0916% |
| 6 | pole | 1.8277% |
| 8 | traffic_sign | 1.2206% |
| 9 | vegetation | 1.9940% |
| 12 | pedestrian | 1.3272% |
| 14 | car | 0.4631% |
| 15 | truck | 0.3427% |
| 16 | bus | 0.7822% |
| 17 | train | 0.8608% |
| 18 | motorcycle | 0.0236% |
| 19 | bicycle | 0.3362% |
| 20 | static | 1.1652% |
| 21 | dynamic | 0.1713% |
| 23 | water | 1.0575% |
| 26 | bridge | 8.9063% |
| 28 | guard_rail | 4.0024% |
| 30 | ballast * | 10.5538% |
| 31 | fastening * | 1.5936% |
| 32 | rail * | 5.4606% |
| 33 | sleeper * | 23.2617% |

### pandar64 (≈40315 points/frame)

| tag | name | fraction |
|---|---|---|
| 0 | unlabeled | 32.1792% |
| 2 | sidewalk | 14.5245% |
| 3 | building | 17.3795% |
| 5 | fence | 0.0929% |
| 6 | pole | 0.4493% |
| 8 | traffic_sign | 0.2882% |
| 9 | vegetation | 1.2674% |
| 12 | pedestrian | 0.1064% |
| 14 | car | 0.0975% |
| 15 | truck | 0.0200% |
| 16 | bus | 0.0425% |
| 17 | train | 0.1203% |
| 18 | motorcycle | 0.0021% |
| 19 | bicycle | 0.0261% |
| 20 | static | 0.3184% |
| 21 | dynamic | 0.0180% |
| 23 | water | 7.8099% |
| 26 | bridge | 1.7100% |
| 28 | guard_rail | 10.5923% |
| 30 | ballast * | 5.7546% |
| 31 | fastening * | 0.3049% |
| 32 | rail * | 1.9697% |
| 33 | sleeper * | 4.9265% |

`*` custom railway tag, name inferred from geometry.
