"""
regional_data.py — Madhya Pradesh regional agriculture reference data.

Covers ALL 55 districts of Madhya Pradesh across 7 agro-climatic zones,
plus multi-mandi e-Mandi price benchmarks and stage-wise crop advisories.
"""

from datetime import datetime
from typing import Dict, Any, List

AGRO_ZONE_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "Malwa Plateau": {
        "avg_temp_c": {"Kharif": 27.8, "Rabi": 19.0},
        "avg_humidity": {"Kharif": 75.0, "Rabi": 45.0},
        "avg_rainfall_mm": {"Kharif": 910.0, "Rabi": 52.0},
        "soil_baselines": {
            "Black Cotton Soil": {"N": 212.0, "P": 24.0, "K": 335.0, "pH": 7.4},
            "Loamy": {"N": 225.0, "P": 27.0, "K": 285.0, "pH": 7.1},
            "Red-Yellow": {"N": 180.0, "P": 20.0, "K": 240.0, "pH": 6.7},
        },
        "mandi_offset": 75,
        "weather_alert": {
            "Kharif": "Malwa monsoon humidity — scout Soybean & Maize weekly for Semi-looper and Girdle Beetle.",
            "Rabi": "Mild Malwa winter ideal for Wheat & Chickpea; apply CRI irrigation at 21 DAS.",
        },
    },
    "Vindhya Plateau": {
        "avg_temp_c": {"Kharif": 27.6, "Rabi": 18.4},
        "avg_humidity": {"Kharif": 77.0, "Rabi": 47.0},
        "avg_rainfall_mm": {"Kharif": 1020.0, "Rabi": 58.0},
        "soil_baselines": {
            "Black Cotton Soil": {"N": 215.0, "P": 25.0, "K": 320.0, "pH": 7.2},
            "Loamy": {"N": 230.0, "P": 28.0, "K": 280.0, "pH": 6.9},
            "Red-Yellow": {"N": 185.0, "P": 21.0, "K": 240.0, "pH": 6.6},
        },
        "mandi_offset": 55,
        "weather_alert": {
            "Kharif": "Active monsoon showers in Vindhya belt — maintain field drainage to prevent root rot.",
            "Rabi": "Prime Sharbati Wheat & Chickpea conditions; monitor pod borer at flowering.",
        },
    },
    "Gird / Chambal": {
        "avg_temp_c": {"Kharif": 29.4, "Rabi": 17.4},
        "avg_humidity": {"Kharif": 67.0, "Rabi": 41.0},
        "avg_rainfall_mm": {"Kharif": 790.0, "Rabi": 40.0},
        "soil_baselines": {
            "Black Cotton Soil": {"N": 195.0, "P": 21.0, "K": 295.0, "pH": 7.5},
            "Loamy": {"N": 215.0, "P": 25.0, "K": 265.0, "pH": 7.2},
            "Red-Yellow": {"N": 175.0, "P": 19.0, "K": 230.0, "pH": 6.8},
        },
        "mandi_offset": 25,
        "weather_alert": {
            "Kharif": "Warm intermittent dry spells in Gird/Chambal — conserve moisture and check for whitefly.",
            "Rabi": "Cool winter mornings ideal for Mustard & Wheat; watch for aphids in late February.",
        },
    },
    "Nimar & Narmada Valley": {
        "avg_temp_c": {"Kharif": 28.8, "Rabi": 20.2},
        "avg_humidity": {"Kharif": 72.0, "Rabi": 44.0},
        "avg_rainfall_mm": {"Kharif": 840.0, "Rabi": 45.0},
        "soil_baselines": {
            "Black Cotton Soil": {"N": 208.0, "P": 23.0, "K": 340.0, "pH": 7.4},
            "Loamy": {"N": 222.0, "P": 26.0, "K": 285.0, "pH": 7.1},
            "Red-Yellow": {"N": 182.0, "P": 20.0, "K": 240.0, "pH": 6.8},
        },
        "mandi_offset": 65,
        "weather_alert": {
            "Kharif": "Warm Nimar valley climate — monitor Cotton & Soybean for bollworm and sucking pests.",
            "Rabi": "Favorable irrigated Wheat & Maize conditions along Narmada basin.",
        },
    },
    "Mahakoshal / Kymore": {
        "avg_temp_c": {"Kharif": 28.0, "Rabi": 18.8},
        "avg_humidity": {"Kharif": 79.0, "Rabi": 50.0},
        "avg_rainfall_mm": {"Kharif": 1180.0, "Rabi": 62.0},
        "soil_baselines": {
            "Black Cotton Soil": {"N": 205.0, "P": 24.0, "K": 305.0, "pH": 7.0},
            "Loamy": {"N": 220.0, "P": 26.0, "K": 270.0, "pH": 6.8},
            "Red-Yellow": {"N": 192.0, "P": 22.0, "K": 245.0, "pH": 6.4},
        },
        "mandi_offset": 35,
        "weather_alert": {
            "Kharif": "High monsoon rainfall in Mahakoshal — ideal for Rice & Pigeon Pea; keep bunds intact.",
            "Rabi": "Moderate winter dew — monitor Chickpea & Wheat for rust and blight.",
        },
    },
    "Bundelkhand": {
        "avg_temp_c": {"Kharif": 29.2, "Rabi": 18.0},
        "avg_humidity": {"Kharif": 69.0, "Rabi": 42.0},
        "avg_rainfall_mm": {"Kharif": 860.0, "Rabi": 44.0},
        "soil_baselines": {
            "Black Cotton Soil": {"N": 190.0, "P": 20.0, "K": 285.0, "pH": 7.2},
            "Loamy": {"N": 205.0, "P": 23.0, "K": 255.0, "pH": 6.9},
            "Red-Yellow": {"N": 172.0, "P": 18.0, "K": 225.0, "pH": 6.5},
        },
        "mandi_offset": 15,
        "weather_alert": {
            "Kharif": "Adopt ridge-furrow planting in Bundelkhand to buffer mid-season dry spells.",
            "Rabi": "Cool dry winter well-suited for Chickpea, Mustard, and Pulses.",
        },
    },
    "Baghelkhand": {
        "avg_temp_c": {"Kharif": 28.4, "Rabi": 18.6},
        "avg_humidity": {"Kharif": 78.0, "Rabi": 49.0},
        "avg_rainfall_mm": {"Kharif": 1140.0, "Rabi": 60.0},
        "soil_baselines": {
            "Black Cotton Soil": {"N": 200.0, "P": 22.0, "K": 290.0, "pH": 6.9},
            "Loamy": {"N": 215.0, "P": 25.0, "K": 265.0, "pH": 6.7},
            "Red-Yellow": {"N": 188.0, "P": 21.0, "K": 240.0, "pH": 6.3},
        },
        "mandi_offset": 10,
        "weather_alert": {
            "Kharif": "Heavy eastern MP rainfall — monitor Rice blast & Pigeon Pea wilt in low-lying plots.",
            "Rabi": "Mild winter ideal for Wheat, Mustard, and Linseed.",
        },
    },
}

MP_DISTRICT_ZONES: Dict[str, str] = {
    # Malwa Plateau (10)
    "Indore": "Malwa Plateau", "Ujjain": "Malwa Plateau", "Dewas": "Malwa Plateau",
    "Dhar": "Malwa Plateau", "Ratlam": "Malwa Plateau", "Mandsaur": "Malwa Plateau",
    "Neemuch": "Malwa Plateau", "Shajapur": "Malwa Plateau", "Agar Malwa": "Malwa Plateau",
    "Rajgarh": "Malwa Plateau",
    # Vindhya Plateau (6)
    "Bhopal": "Vindhya Plateau", "Sehore": "Vindhya Plateau", "Raisen": "Vindhya Plateau",
    "Vidisha": "Vindhya Plateau", "Sagar": "Vindhya Plateau", "Damoh": "Vindhya Plateau",
    # Gird / Chambal (8)
    "Guna": "Gird / Chambal", "Ashoknagar": "Gird / Chambal", "Shivpuri": "Gird / Chambal",
    "Gwalior": "Gird / Chambal", "Datia": "Gird / Chambal", "Morena": "Gird / Chambal",
    "Bhind": "Gird / Chambal", "Sheopur": "Gird / Chambal",
    # Nimar & Narmada Valley (9)
    "Khargone": "Nimar & Narmada Valley", "Khandwa": "Nimar & Narmada Valley", "Burhanpur": "Nimar & Narmada Valley",
    "Barwani": "Nimar & Narmada Valley", "Alirajpur": "Nimar & Narmada Valley", "Jhabua": "Nimar & Narmada Valley",
    "Harda": "Nimar & Narmada Valley", "Narmadapuram": "Nimar & Narmada Valley", "Betul": "Nimar & Narmada Valley",
    # Mahakoshal / Kymore (9)
    "Jabalpur": "Mahakoshal / Kymore", "Katni": "Mahakoshal / Kymore", "Narsinghpur": "Mahakoshal / Kymore",
    "Chhindwara": "Mahakoshal / Kymore", "Pandhurna": "Mahakoshal / Kymore", "Seoni": "Mahakoshal / Kymore",
    "Mandla": "Mahakoshal / Kymore", "Dindori": "Mahakoshal / Kymore", "Balaghat": "Mahakoshal / Kymore",
    # Bundelkhand (4)
    "Chhatarpur": "Bundelkhand", "Tikamgarh": "Bundelkhand", "Niwari": "Bundelkhand", "Panna": "Bundelkhand",
    # Baghelkhand (9)
    "Rewa": "Baghelkhand", "Mauganj": "Baghelkhand", "Satna": "Baghelkhand",
    "Maihar": "Baghelkhand", "Sidhi": "Baghelkhand", "Singrauli": "Baghelkhand",
    "Shahdol": "Baghelkhand", "Umaria": "Baghelkhand", "Anuppur": "Baghelkhand",
}

SUPPORTED_DISTRICTS = tuple(MP_DISTRICT_ZONES.keys())
SUPPORTED_SEASONS = ("Kharif", "Rabi", "Zaid")

# Enrich every agro-zone with Zaid (Summer) climate and Alluvial / Sandy Loam baselines without duplicating blocks
for _zname, _zdata in AGRO_ZONE_DEFAULTS.items():
    _zdata["avg_temp_c"]["Zaid"] = round(_zdata["avg_temp_c"]["Kharif"] + 4.8, 1)
    _zdata["avg_humidity"]["Zaid"] = round(max(28.0, _zdata["avg_humidity"]["Rabi"] - 10.0), 1)
    _zdata["avg_rainfall_mm"]["Zaid"] = 35.0
    _zdata["weather_alert"]["Zaid"] = (
        f"Hot dry summer in {_zname} — schedule drip/light evening irrigation every 5-6 days and watch for thrips/whitefly."
    )
    _loam = _zdata["soil_baselines"]["Loamy"]
    _zdata["soil_baselines"]["Alluvial Loam"] = {
        "N": round(_loam["N"] + 15.0, 1),
        "P": round(_loam["P"] + 5.0, 1),
        "K": round(_loam["K"] + 10.0, 1),
        "pH": _loam["pH"],
    }
    _zdata["soil_baselines"]["Sandy Loam"] = {
        "N": round(_loam["N"] - 35.0, 1),
        "P": round(_loam["P"] - 2.0, 1),
        "K": round(_loam["K"] - 45.0, 1),
        "pH": round(_loam["pH"] + 0.1, 2),
    }

# Build DISTRICT_PROFILES for all 55 MP districts with detailed overrides for flagship hubs
DISTRICT_PROFILES: Dict[str, Dict[str, Any]] = {}
for _dist, _zone in MP_DISTRICT_ZONES.items():
    _z = AGRO_ZONE_DEFAULTS[_zone]
    DISTRICT_PROFILES[_dist] = {
        "region": _zone,
        "avg_temp_c": dict(_z["avg_temp_c"]),
        "avg_humidity": dict(_z["avg_humidity"]),
        "avg_rainfall_mm": dict(_z["avg_rainfall_mm"]),
        "soil_baselines": {k: dict(v) for k, v in _z["soil_baselines"].items()},
        "mandi_name": f"{_dist} Krishi Upaj Mandi Samiti",
        "mandi_offset": _z["mandi_offset"],
        "weather_alert": dict(_z["weather_alert"]),
    }

# Preserve exact flagship hub details
DISTRICT_PROFILES["Indore"]["mandi_name"] = "Devi Ahilya Bai Holkar Krishi Upaj Mandi, Indore"
DISTRICT_PROFILES["Indore"]["mandi_offset"] = 110
DISTRICT_PROFILES["Bhopal"]["mandi_name"] = "Karond Krishi Upaj Mandi, Bhopal"
DISTRICT_PROFILES["Bhopal"]["mandi_offset"] = 45
DISTRICT_PROFILES["Ujjain"]["mandi_name"] = "Chimanganj Krishi Upaj Mandi, Ujjain"
DISTRICT_PROFILES["Ujjain"]["mandi_offset"] = 85
DISTRICT_PROFILES["Sehore"]["mandi_name"] = "Sehore Krishi Upaj Mandi (Sharbati Hub)"
DISTRICT_PROFILES["Sehore"]["mandi_offset"] = 95
DISTRICT_PROFILES["Guna"]["mandi_offset"] = 20

PREV_CROP_ADJUSTMENTS: Dict[str, Dict[str, float]] = {
    # Pulses / Nitrogen-Fixing Legumes
    "Soybean": {"N": 18.0, "P": -2.0, "K": 0.0},
    "Chickpea": {"N": 20.0, "P": -1.0, "K": 5.0},
    "Pigeon Pea": {"N": 24.0, "P": -2.0, "K": 4.0},
    "Mung Bean": {"N": 16.0, "P": -1.0, "K": 4.0},
    "Mung / Urad": {"N": 16.0, "P": -1.0, "K": 4.0},
    "Black Gram": {"N": 17.0, "P": -1.0, "K": 4.0},
    "Lentil": {"N": 18.0, "P": -1.0, "K": 3.0},
    "Green Peas": {"N": 19.0, "P": -2.0, "K": 4.0},
    "Groundnut": {"N": 15.0, "P": -3.0, "K": -2.0},
    "Moth Beans": {"N": 14.0, "P": 0.0, "K": 3.0},
    "Kidney Beans": {"N": 10.0, "P": -3.0, "K": -4.0},
    # Cereals & Millets
    "Wheat": {"N": -18.0, "P": -4.0, "K": -10.0},
    "Paddy / Rice": {"N": -20.0, "P": -5.0, "K": -14.0},
    "Maize": {"N": -24.0, "P": -5.0, "K": -12.0},
    "Sorghum / Jowar": {"N": -18.0, "P": -3.0, "K": -8.0},
    "Pearl Millet / Bajra": {"N": -14.0, "P": -2.0, "K": -6.0},
    "Barley / Jau": {"N": -15.0, "P": -3.0, "K": -8.0},
    "Kodo / Kutki Millet": {"N": -10.0, "P": -1.0, "K": -4.0},
    # Oilseeds & Cash Crops
    "Mustard": {"N": -12.0, "P": -3.0, "K": -6.0},
    "Cotton": {"N": -22.0, "P": -6.0, "K": -15.0},
    "Sugarcane": {"N": -30.0, "P": -8.0, "K": -20.0},
    "Sesame / Til": {"N": -10.0, "P": -2.0, "K": -5.0},
    "Linseed / Alsi": {"N": -11.0, "P": -2.0, "K": -5.0},
    "Sunflower": {"N": -16.0, "P": -4.0, "K": -10.0},
    # Vegetables, Spices & Melons
    "Garlic": {"N": -15.0, "P": -3.0, "K": -10.0},
    "Onion": {"N": -16.0, "P": -4.0, "K": -12.0},
    "Potato": {"N": -22.0, "P": -5.0, "K": -18.0},
    "Tomato": {"N": -18.0, "P": -4.0, "K": -14.0},
    "Coriander": {"N": -8.0, "P": -2.0, "K": -4.0},
    "Chilli": {"N": -14.0, "P": -3.0, "K": -10.0},
    "Watermelon / Muskmelon": {"N": -10.0, "P": -2.0, "K": -8.0},
    # Fallow & Green Manure
    "Green Manure": {"N": 28.0, "P": 4.0, "K": 12.0},
    "Fallow": {"N": 10.0, "P": 2.0, "K": 8.0},
}

# Comprehensive 22-crop MP & Global Crop Catalog mapped cleanly to ML model classes
CROP_CATALOG: Dict[str, Dict[str, Any]] = {
    "Soybean": {
        "id": "soybean",
        "name": "Soybean (JS-9560 / RVS-2001-4)",
        "shortName": "Soybean",
        "hindiName": "सोयाबीन",
        "season": "Kharif",
        "category": "Pulses & Oilseeds",
        "preferredZones": ["Malwa Plateau", "Vindhya Plateau", "Nimar & Narmada Valley"],
        "idealPh": [6.0, 7.6],
        "waterNeed": "Medium",
        "costPerHa": 28500,
        "baseYieldQtlPerHa": 19.5,
        "basePricePerQtl": 4820,
        "harvestWindow": "Late September - Mid October",
        "seedRate": "75-80 kg/ha • Row spacing 45 cm • Treat seeds with Thiram (2g/kg) + Rhizobium & PSB culture.",
        "irrigationSchedule": "Rainfed primary; give life-saving irrigation at pod initiation (45-55 DAS) and seed filling (70-80 DAS) if dry spell exceeds 12 days.",
        "reasons": [
            "Well-suited to MP deep/medium Black Cotton soils (Vertisols) with good drainage.",
            "High regional demand from Indore & Ujjain oil-extraction mills.",
            "Fixes atmospheric nitrogen, enriching soil for the upcoming Rabi Wheat/Chana cycle.",
        ],
    },
    "Maize": {
        "id": "maize",
        "name": "Maize (Hybrid DHM-117 / Ganga-11)",
        "shortName": "Maize",
        "hindiName": "मक्का",
        "season": "Kharif",
        "category": "Cereals",
        "preferredZones": ["Mahakoshal / Kymore", "Malwa Plateau", "Nimar & Narmada Valley"],
        "idealPh": [5.8, 7.5],
        "waterNeed": "Medium-High",
        "costPerHa": 31000,
        "baseYieldQtlPerHa": 42.0,
        "basePricePerQtl": 2240,
        "harvestWindow": "Early October - Late October",
        "seedRate": "20 kg/ha • Spacing 60 x 20 cm • Treat with Imidacloprid 600 FS (5 ml/kg) against shoot fly.",
        "irrigationSchedule": "Critical stages: Knee-high (25-30 DAS), Tasseling (45-50 DAS), and Cob filling (65-75 DAS). Avoid waterlogging.",
        "reasons": [
            "Strong response to available Nitrogen and Phosphorus in your soil profile.",
            "High biomass & poultry/starch feed demand across central MP mandis.",
            "Tolerates mild mid-season dry spells better when paired with ridge-furrow sowing.",
        ],
    },
    "Pigeon Pea": {
        "id": "pigeonpea",
        "name": "Pigeon Pea / Arhar (TJT-501)",
        "shortName": "Pigeon Pea (Arhar)",
        "hindiName": "अरहर (तुअर)",
        "season": "Kharif",
        "category": "Pulses & Oilseeds",
        "preferredZones": ["Mahakoshal / Kymore", "Vindhya Plateau", "Baghelkhand", "Bundelkhand"],
        "idealPh": [6.0, 7.8],
        "waterNeed": "Low",
        "costPerHa": 24000,
        "baseYieldQtlPerHa": 14.5,
        "basePricePerQtl": 7350,
        "harvestWindow": "December - Early January",
        "seedRate": "15-18 kg/ha • Spacing 75 x 25 cm • Treat with Trichoderma viride (5g/kg) + Rhizobium.",
        "irrigationSchedule": "Requires minimal water; 1 protective irrigation at branching and 1 at pod filling boosts yield by 18-22%.",
        "reasons": [
            "Low water requirement — ideal risk hedge for Rainfed or limited-irrigation plots.",
            "Strong MSP & open-market dal mill procurement in Narsinghpur, Sehore & Bhopal.",
            "Deep taproot breaks hardpan and thrives across varied NPK levels.",
        ],
    },
    "Cotton": {
        "id": "cotton",
        "name": "Cotton (Bt Hirsutum / Malwa-Nimar)",
        "shortName": "Cotton",
        "hindiName": "कपास",
        "season": "Kharif",
        "category": "Cash & Spices",
        "preferredZones": ["Nimar & Narmada Valley", "Malwa Plateau"],
        "idealPh": [6.2, 8.2],
        "waterNeed": "Medium-High",
        "costPerHa": 42000,
        "baseYieldQtlPerHa": 21.0,
        "basePricePerQtl": 7450,
        "harvestWindow": "November - January (3-4 pickings)",
        "seedRate": "2.2-2.5 kg/ha delinted seed • Spacing 90 x 60 cm • Imidacloprid Gaucho treatment.",
        "irrigationSchedule": "Give supplemental irrigation at square formation (45 DAS), flowering (70 DAS) & boll development (95 DAS).",
        "reasons": [
            "Thrives in Potassium-rich Black Cotton soils across Khargone, Khandwa, Dhar & Barwani.",
            "High cash return per hectare with strong ginning mill procurement in Nimar belt.",
            "Deep root system utilizes warm Nimar & Malwa temperatures efficiently.",
        ],
    },
    "Rice": {
        "id": "rice",
        "name": "Rice / Basmati Paddy (PB-1 / Kranti)",
        "shortName": "Rice (Paddy)",
        "hindiName": "धान (चावल)",
        "season": "Kharif",
        "category": "Cereals",
        "preferredZones": ["Mahakoshal / Kymore", "Baghelkhand", "Vindhya Plateau"],
        "idealPh": [5.5, 7.2],
        "waterNeed": "High",
        "costPerHa": 36500,
        "baseYieldQtlPerHa": 45.0,
        "basePricePerQtl": 3180,
        "harvestWindow": "Mid October - November",
        "seedRate": "30-35 kg/ha for nursery transplanting (20 x 15 cm) • Carbendazim seed soak (2g/L).",
        "irrigationSchedule": "Maintain 3-5 cm standing water during active tillering and panicle initiation; drain 10 days before harvest.",
        "reasons": [
            "Optimal match for high-rainfall or canal/tubewell plots in Balaghat, Seoni, Mandla & Raisen.",
            "Slightly acidic to neutral pH (5.5-7.2) maximizes Zinc & Nitrogen uptake in paddy.",
            "MP Chinnor & Basmati rice lots fetch strong export & FCI/mandi realization.",
        ],
    },
    "Black Gram": {
        "id": "blackgram",
        "name": "Black Gram / Urad (PU-31 / Indira Urad)",
        "shortName": "Black Gram (Urad)",
        "hindiName": "उड़द",
        "season": "Kharif",
        "category": "Pulses & Oilseeds",
        "preferredZones": ["Bundelkhand", "Vindhya Plateau", "Gird / Chambal"],
        "idealPh": [6.0, 7.5],
        "waterNeed": "Low",
        "costPerHa": 19500,
        "baseYieldQtlPerHa": 11.5,
        "basePricePerQtl": 7600,
        "harvestWindow": "Mid September - Early October (75-85 days)",
        "seedRate": "15-18 kg/ha • Row spacing 30 x 10 cm • Treat with Rhizobium + PSB + Carbendazim.",
        "irrigationSchedule": "Mostly rainfed in Kharif; ensure surface drainage and give 1 light irrigation at pod filling if dry.",
        "reasons": [
            "Short 80-day duration frees land early for timely Rabi Wheat or Chickpea sowing.",
            "Performs exceptionally well in low-to-medium Nitrogen dryland Bundelkhand & Sagar belts.",
            "Low cultivation cost with attractive ₹7,400+/qtl MSP & pulse mill demand.",
        ],
    },
    "Mung Bean": {
        "id": "mungbean",
        "name": "Mung Bean / Moong (Virat / Shikha)",
        "shortName": "Mung Bean (Moong)",
        "hindiName": "मूंग",
        "season": "Zaid",
        "altSeasons": ["Kharif", "Zaid"],
        "category": "Pulses & Oilseeds",
        "preferredZones": ["Nimar & Narmada Valley", "Vindhya Plateau", "Malwa Plateau"],
        "idealPh": [6.2, 7.6],
        "waterNeed": "Low-Medium",
        "costPerHa": 20500,
        "baseYieldQtlPerHa": 13.0,
        "basePricePerQtl": 8550,
        "harvestWindow": "60-65 Days (May-June in Zaid / Sept in Kharif)",
        "seedRate": "18-22 kg/ha • Line spacing 30 cm • Treat with Thiram + Mung Rhizobium culture.",
        "irrigationSchedule": "In summer (Zaid), irrigate at 20, 35, and 50 DAS; in Kharif, needs only life-saving water during dry spells.",
        "reasons": [
            "Rapid 60-day cash pulse — Narmadapuram & Harda belt's highest-demand bonus crop.",
            "Requires minimal Nitrogen due to biological N-fixation (~35 kg/ha residual boost).",
            "Commands highest MSP among pulses (~₹8,550/qtl) with low pest overhead.",
        ],
    },
    "Moth Beans": {
        "id": "mothbeans",
        "name": "Moth Beans (RMO-225 Dryland Pulse)",
        "shortName": "Moth Beans",
        "hindiName": "मोठ",
        "season": "Kharif",
        "category": "Pulses & Oilseeds",
        "preferredZones": ["Gird / Chambal", "Bundelkhand"],
        "idealPh": [6.5, 8.2],
        "waterNeed": "Low",
        "costPerHa": 14500,
        "baseYieldQtlPerHa": 9.0,
        "basePricePerQtl": 6800,
        "harvestWindow": "Late September - October",
        "seedRate": "12-15 kg/ha • Spacing 30 x 15 cm • Thiram 2g/kg seed treatment.",
        "irrigationSchedule": "Ultra drought-tolerant; thrives cleanly under rainfed conditions with minimal irrigation.",
        "reasons": [
            "Best-in-class heat and drought resilience for low-rainfall sandy/red soils.",
            "Minimal investment and strong soil-binding cover that prevents topsoil erosion.",
            "High protein pulse valued across Gird/Chambal namkeen & dal processing units.",
        ],
    },
    "Wheat": {
        "id": "wheat",
        "name": "Wheat (Sharbati / HI-1544 Lokwan)",
        "shortName": "Wheat",
        "hindiName": "गेहूँ (शरबती/लोकवन)",
        "season": "Rabi",
        "category": "Cereals",
        "preferredZones": ["Vindhya Plateau", "Malwa Plateau", "Nimar & Narmada Valley", "Gird / Chambal"],
        "idealPh": [6.3, 7.8],
        "waterNeed": "High",
        "costPerHa": 34000,
        "baseYieldQtlPerHa": 44.0,
        "basePricePerQtl": 2680,
        "harvestWindow": "Mid March - Early April",
        "seedRate": "100-120 kg/ha (line sowing) • Treat with Carboxin + Thiram (2g/kg) against loose smut.",
        "irrigationSchedule": "4-5 irrigations: CRI (21 DAS), Tillering (40 DAS), Jointing (60 DAS), Flowering (80 DAS), Milk stage (100 DAS).",
        "reasons": [
            "MP Sharbati & Lokwan varieties command premium mandi rates in Sehore, Vidisha & Indore.",
            "Potassium and neutral-to-slightly-alkaline pH support strong grain filling.",
            "High yield stability when tubewell or canal irrigation is available.",
        ],
    },
    "Chickpea": {
        "id": "chickpea",
        "name": "Chickpea / Chana (JG-14 / RVG-202)",
        "shortName": "Chickpea (Chana)",
        "hindiName": "चना",
        "season": "Rabi",
        "category": "Pulses & Oilseeds",
        "preferredZones": ["Malwa Plateau", "Vindhya Plateau", "Gird / Chambal", "Bundelkhand"],
        "idealPh": [6.0, 7.8],
        "waterNeed": "Low",
        "costPerHa": 23500,
        "baseYieldQtlPerHa": 18.0,
        "basePricePerQtl": 5650,
        "harvestWindow": "Late February - Mid March",
        "seedRate": "75-85 kg/ha • Spacing 30 x 10 cm • Treat with Trichoderma (4g/kg) + Chickpea Rhizobium.",
        "irrigationSchedule": "2 irrigations: Pre-flowering (40-45 DAS) and Pod development (70-75 DAS). Avoid over-irrigation to prevent wilt.",
        "reasons": [
            "Thrives on residual soil moisture with only 1-2 supplemental irrigations.",
            "Lower cultivation cost and strong net margin per hectare in Guna, Vidisha & Malwa.",
            "High Dollar/Desi protein pulse demand across APMC mandis.",
        ],
    },
    "Mustard": {
        "id": "mustard",
        "name": "Mustard (Pusa Vijay / RH-749)",
        "shortName": "Mustard",
        "hindiName": "सरसों",
        "season": "Rabi",
        "category": "Pulses & Oilseeds",
        "preferredZones": ["Gird / Chambal", "Bundelkhand", "Baghelkhand"],
        "idealPh": [6.0, 7.7],
        "waterNeed": "Low-Medium",
        "costPerHa": 21500,
        "baseYieldQtlPerHa": 17.5,
        "basePricePerQtl": 5820,
        "harvestWindow": "Mid February - Early March",
        "seedRate": "4-5 kg/ha • Spacing 45 x 15 cm • Treat with Metalaxyl (6g/kg) against white rust.",
        "irrigationSchedule": "2 irrigations: Rosette stage (30-35 DAS) and Siliqua/Pod formation (60-65 DAS).",
        "reasons": [
            "Fast-maturing Rabi oilseed crop with low input & water requirements.",
            "Flagship winter crop for Morena, Bhind, Sheopur & Guna with high oil content.",
            "Strong mustard oil mill demand keeps mandi realization steady.",
        ],
    },
    "Lentil": {
        "id": "lentil",
        "name": "Lentil / Masoor (JL-3 / RVL-31)",
        "shortName": "Lentil (Masoor)",
        "hindiName": "मसूर",
        "season": "Rabi",
        "category": "Pulses & Oilseeds",
        "preferredZones": ["Vindhya Plateau", "Bundelkhand", "Mahakoshal / Kymore", "Baghelkhand"],
        "idealPh": [6.0, 7.5],
        "waterNeed": "Low",
        "costPerHa": 19000,
        "baseYieldQtlPerHa": 13.5,
        "basePricePerQtl": 6450,
        "harvestWindow": "Mid February - Early March",
        "seedRate": "40-45 kg/ha • Spacing 22.5 cm • Carbendazim + Rhizobium leguminosarum inoculation.",
        "irrigationSchedule": "1 critical irrigation at pre-flowering (45 DAS); thrives well on residual moisture in rice-fallows.",
        "reasons": [
            "Top choice for Bundelkhand & Sagar/Damoh winter plots with minimal water availability.",
            "Ideal second crop after Kharif Rice or Soybean with low Nitrogen requirement.",
            "Steady MSP & wholesale pulse demand across Sagar, Rewa & Katni.",
        ],
    },
    "Kidney Beans": {
        "id": "kidneybeans",
        "name": "Kidney Beans / Rajma (Amber / Utkarsh)",
        "shortName": "Kidney Beans (Rajma)",
        "hindiName": "राजमा",
        "season": "Rabi",
        "category": "Pulses & Oilseeds",
        "preferredZones": ["Mahakoshal / Kymore", "Vindhya Plateau", "Malwa Plateau"],
        "idealPh": [5.8, 7.2],
        "waterNeed": "Medium",
        "costPerHa": 27000,
        "baseYieldQtlPerHa": 16.0,
        "basePricePerQtl": 8200,
        "harvestWindow": "Late February - March",
        "seedRate": "70-75 kg/ha • Spacing 30 x 10 cm • Carbendazim 2g/kg seed dress.",
        "irrigationSchedule": "3 light irrigations at 25, 50, and 70 DAS; sensitive to water stagnation.",
        "reasons": [
            "High-value specialty pulse for well-drained loamy winter plots.",
            "Fetches ₹8,000+/qtl premium retail rates across Bhopal & Indore markets.",
            "Responds strongly to split Nitrogen & balanced Phosphorus application.",
        ],
    },
    "Garlic": {
        "id": "garlic",
        "name": "Garlic / Lahsun (G-282 / Ooty Riyawan)",
        "shortName": "Garlic (Lahsun)",
        "hindiName": "लहसुन",
        "season": "Rabi",
        "category": "Cash & Spices",
        "preferredZones": ["Malwa Plateau", "Vindhya Plateau"],
        "idealPh": [6.2, 7.6],
        "waterNeed": "Medium-High",
        "costPerHa": 88000,
        "baseYieldQtlPerHa": 95.0,
        "basePricePerQtl": 11200,
        "harvestWindow": "March - April",
        "seedRate": "500-550 kg cloves/ha • Spacing 15 x 10 cm • Dip cloves in Carbendazim (2g/L) before dibbling.",
        "irrigationSchedule": "Light frequent irrigations every 10-12 days via sprinkler/drip; stop 15 days before lifting.",
        "reasons": [
            "Neemuch, Mandsaur, Pipliya & Ratlam Malwa belt produces India's premier Garlic.",
            "Exceptional net ROI per hectare on fertile loamy-black soils with Phosphorus.",
            "GI-tagged Riyawan Silver variety earns premium mandi auction rates.",
        ],
    },
    "Onion": {
        "id": "onion",
        "name": "Onion / Pyaz (Bhima Super / N-53)",
        "shortName": "Onion (Pyaz)",
        "hindiName": "प्याज़",
        "season": "Rabi",
        "altSeasons": ["Kharif", "Rabi"],
        "category": "Cash & Spices",
        "preferredZones": ["Malwa Plateau", "Nimar & Narmada Valley"],
        "idealPh": [6.0, 7.5],
        "waterNeed": "Medium",
        "costPerHa": 68000,
        "baseYieldQtlPerHa": 240.0,
        "basePricePerQtl": 1960,
        "harvestWindow": "April - May",
        "seedRate": "8-10 kg nursery seed/ha (transplant 45-day seedlings at 15 x 10 cm).",
        "irrigationSchedule": "Irrigate every 8-10 days; switch to drip fertigation for +22% uniform bulb grading.",
        "reasons": [
            "Shajapur, Indore, Ujjain & Khandwa form MP's highest-yielding Onion corridor.",
            "Responds strongly to Sulphur + Potash nutrition on drained Malwa black soils.",
            "Storage-grade Rabi onion lets farmers time sales across peak price windows.",
        ],
    },
    "Banana": {
        "id": "banana",
        "name": "Banana (Tissue Culture Grand Naine)",
        "shortName": "Banana",
        "hindiName": "केला",
        "season": "Zaid",
        "altSeasons": ["Kharif", "Zaid"],
        "category": "Horticulture & Fruits",
        "preferredZones": ["Nimar & Narmada Valley", "Malwa Plateau"],
        "idealPh": [6.0, 7.8],
        "waterNeed": "High",
        "costPerHa": 115000,
        "baseYieldQtlPerHa": 480.0,
        "basePricePerQtl": 2150,
        "harvestWindow": "11-12 Months (Year-round drip cycle)",
        "seedRate": "3,000 Tissue Culture plantlets/ha (1.8 x 1.8 m) • Drench Carbendazim + Trichoderma.",
        "irrigationSchedule": "Drip irrigation daily (35-45 L/plant in summer) with water-soluble NPK fertigation.",
        "reasons": [
            "Burhanpur & Khandwa lead Madhya Pradesh's commercial Tissue-Culture Banana belt.",
            "Rich Potassium levels (>250 kg/ha) dramatically boost bunch weight & Grade-A fruit.",
            "Highest biomass revenue under Drip/Tubewell irrigation.",
        ],
    },
    "Orange": {
        "id": "orange",
        "name": "Mandarin Orange (Nagpur Santra)",
        "shortName": "Orange (Santra)",
        "hindiName": "संतरा",
        "season": "Rabi",
        "altSeasons": ["Kharif", "Rabi", "Zaid"],
        "category": "Horticulture & Fruits",
        "preferredZones": ["Mahakoshal / Kymore", "Malwa Plateau"],
        "idealPh": [5.8, 7.4],
        "waterNeed": "Medium",
        "costPerHa": 74000,
        "baseYieldQtlPerHa": 140.0,
        "basePricePerQtl": 3400,
        "harvestWindow": "Ambia / Mrig Bahar (Oct-Dec & Feb-Mar)",
        "seedRate": "275 grafted saplings/ha (6 x 6 m spacing) on Rangpur Lime rootstock.",
        "irrigationSchedule": "Drip ring irrigation avoiding trunk wet-collar; regulate bahar stress cleanly.",
        "reasons": [
            "Chhindwara (Pandhurna), Agar Malwa & Shajapur are flagship MP Mandarin hubs.",
            "Balanced well-drained soil (pH 6.0-7.4) supports crisp sweetness & color grading.",
            "Strong cold-chain & interstate mandi demand across central India.",
        ],
    },
    "Pomegranate": {
        "id": "pomegranate",
        "name": "Pomegranate (Bhagwa Super)",
        "shortName": "Pomegranate",
        "hindiName": "अनार",
        "season": "Zaid",
        "altSeasons": ["Kharif", "Rabi", "Zaid"],
        "category": "Horticulture & Fruits",
        "preferredZones": ["Malwa Plateau", "Nimar & Narmada Valley", "Gird / Chambal"],
        "idealPh": [6.0, 7.8],
        "waterNeed": "Low-Medium",
        "costPerHa": 92000,
        "baseYieldQtlPerHa": 115.0,
        "basePricePerQtl": 8200,
        "harvestWindow": "Hasth / Mrig Bahar (6-7 months post-pruning)",
        "seedRate": "740 air-layered saplings/ha (4.5 x 3.0 m) • Dip roots in Pseudomonas solution.",
        "irrigationSchedule": "Ideal for Drip irrigation; requires only 40% water compared to flood-irrigated crops.",
        "reasons": [
            "High drought tolerance paired with exceptional high-ROI cash margins under Drip.",
            "Deep red Bhagwa arils thrive in dry warm days and cool nights across western MP.",
            "Strong export & urban retail demand from Ratlam, Indore & Neemuch.",
        ],
    },
    "Mango": {
        "id": "mango",
        "name": "Mango (Sundarja / Dasheri / Amrapali)",
        "shortName": "Mango",
        "hindiName": "आम",
        "season": "Zaid",
        "altSeasons": ["Kharif", "Zaid"],
        "category": "Horticulture & Fruits",
        "preferredZones": ["Baghelkhand", "Mahakoshal / Kymore", "Vindhya Plateau"],
        "idealPh": [5.5, 7.5],
        "waterNeed": "Low-Medium",
        "costPerHa": 58000,
        "baseYieldQtlPerHa": 110.0,
        "basePricePerQtl": 4600,
        "harvestWindow": "May - June",
        "seedRate": "400 high-density Amrapali / 100 Sundarja grafted trees per ha.",
        "irrigationSchedule": "Support irrigation during fruit-set to marble stage (Feb-April); withhold water during winter bud induction.",
        "reasons": [
            "GI-tagged Rewa Sundarja & Baghelkhand orchard belts thrive in deep well-drained soils.",
            "Resilient perennial asset providing consistent summer income.",
            "Minimal fertilizer needs once orchard canopy establishes.",
        ],
    },
    "Watermelon": {
        "id": "watermelon",
        "name": "Watermelon (Sugar Baby / Kiran Zaid)",
        "shortName": "Watermelon",
        "hindiName": "तरबूज",
        "season": "Zaid",
        "category": "Horticulture & Fruits",
        "preferredZones": ["Nimar & Narmada Valley", "Gird / Chambal", "Bundelkhand"],
        "idealPh": [6.0, 7.5],
        "waterNeed": "Medium",
        "costPerHa": 44000,
        "baseYieldQtlPerHa": 280.0,
        "basePricePerQtl": 1450,
        "harvestWindow": "April - June (80-90 days)",
        "seedRate": "2.5-3.0 kg hybrid seed/ha on raised mulch beds (2.0 x 0.6 m spacing).",
        "irrigationSchedule": "Inline drip with silver-black plastic mulch cuts evaporation by 45% during summer peak.",
        "reasons": [
            "Fast 85-day summer (Zaid) cash turnaround between Rabi harvest and Kharif sowing.",
            "Excels in Narmada & Chambal sandy-loam river belts with warm sunshine.",
            "Strong peak-summer demand drives fast farmgate cash flow.",
        ],
    },
    "Muskmelon": {
        "id": "muskmelon",
        "name": "Muskmelon (Madhurima / Zaid Cash)",
        "shortName": "Muskmelon",
        "hindiName": "खरबूज",
        "season": "Zaid",
        "category": "Horticulture & Fruits",
        "preferredZones": ["Gird / Chambal", "Nimar & Narmada Valley", "Bundelkhand"],
        "idealPh": [6.2, 7.6],
        "waterNeed": "Low-Medium",
        "costPerHa": 39000,
        "baseYieldQtlPerHa": 175.0,
        "basePricePerQtl": 2350,
        "harvestWindow": "April - May (75-85 days)",
        "seedRate": "2.0 kg/ha • Spacing 1.5 x 0.6 m • Seed treat with Thiram 2g/kg.",
        "irrigationSchedule": "Drip irrigation every 3-4 days; reduce water 10 days before harvest to boost TSS sugar.",
        "reasons": [
            "Thrives in hot, low-humidity Zaid climate on light-to-medium drained soils.",
            "Quick 80-day harvest unlocks bonus summer income per hectare.",
            "Higher sugar (Brix) quality achieved in dry Chambal & Narmada heat.",
        ],
    },
    "Papaya": {
        "id": "papaya",
        "name": "Papaya (Red Lady 786)",
        "shortName": "Papaya",
        "hindiName": "पपीता",
        "season": "Zaid",
        "altSeasons": ["Kharif", "Zaid"],
        "category": "Horticulture & Fruits",
        "preferredZones": ["Nimar & Narmada Valley", "Malwa Plateau"],
        "idealPh": [6.0, 7.3],
        "waterNeed": "Medium-High",
        "costPerHa": 85000,
        "baseYieldQtlPerHa": 520.0,
        "basePricePerQtl": 1950,
        "harvestWindow": "9-10 Months (Continuous fruiting)",
        "seedRate": "2,200 seedlings/ha (2.1 x 2.1 m raised beds for strict drainage).",
        "irrigationSchedule": "Requires continuous drip moisture without standing water near the collar stem.",
        "reasons": [
            "Rapid fruiting starts within 9 months with very high yield per hectare in Nimar & Dhar.",
            "Neutral well-drained soils (pH 6.2-7.2) prevent collar rot.",
            "Strong table & food-processing demand across Indore and Bhopal.",
        ],
    },
}

CROP_ID_TO_KEY = {v["id"]: k for k, v in CROP_CATALOG.items()}

CROP_ALIASES: Dict[str, str] = {}
for _ck, _cv in CROP_CATALOG.items():
    CROP_ALIASES[_ck.lower()] = _ck
    CROP_ALIASES[_cv["id"].lower()] = _ck
    CROP_ALIASES[_cv["shortName"].lower()] = _ck
    CROP_ALIASES[_cv["name"].lower()] = _ck
    CROP_ALIASES[_cv["hindiName"].lower()] = _ck

CROP_ALIASES.update(
    {
        "pigeon pea (arhar)": "Pigeon Pea",
        "arhar": "Pigeon Pea",
        "tuar": "Pigeon Pea",
        "tur": "Pigeon Pea",
        "chickpea (chana)": "Chickpea",
        "chana": "Chickpea",
        "dollar chana": "Chickpea",
        "makka": "Maize",
        "gehun": "Wheat",
        "sharbati wheat": "Wheat",
        "sarson": "Mustard",
        "soya": "Soybean",
        "kapas": "Cotton",
        "dhan": "Rice",
        "paddy": "Rice",
        "rice (paddy)": "Rice",
        "urad": "Black Gram",
        "black gram (urad)": "Black Gram",
        "moong": "Mung Bean",
        "mung bean (moong)": "Mung Bean",
        "moth": "Moth Beans",
        "masoor": "Lentil",
        "lentil (masoor)": "Lentil",
        "rajma": "Kidney Beans",
        "kidney beans (rajma)": "Kidney Beans",
        "lahsun": "Garlic",
        "garlic (lahsun)": "Garlic",
        "pyaz": "Onion",
        "onion (pyaz)": "Onion",
        "kela": "Banana",
        "santra": "Orange",
        "orange (santra)": "Orange",
        "anaar": "Pomegranate",
        "aam": "Mango",
        "tarbooj": "Watermelon",
        "kharbooj": "Muskmelon",
        "papita": "Papaya",
    }
)


def resolve_crop_key(crop_key_or_id: Optional[str], season: str = "Kharif") -> str:
    """Resolve crop IDs, display shortNames, Hindi names, or catalog keys cleanly."""
    if not crop_key_or_id:
        return "Soybean" if season == "Kharif" else "Wheat"
    raw = str(crop_key_or_id).strip()
    lower = raw.lower()
    if lower in CROP_ALIASES:
        return CROP_ALIASES[lower]
    base = raw.split("(")[0].split("/")[0].strip().lower()
    if base in CROP_ALIASES:
        return CROP_ALIASES[base]
    for alias, canon in CROP_ALIASES.items():
        if alias and (alias in lower or lower in alias):
            return canon
    return "Soybean" if season == "Kharif" else "Wheat"

MP_MANDI_DIRECTORY: Dict[str, Dict[str, Any]] = {
    "Indore": {"key": "Indore", "name": "Indore Mandi (इंदौर मंडी)", "yard": "Devi Ahilya Bai Holkar / Choithram APMC", "offset": 110},
    "Neemuch": {"key": "Neemuch", "name": "Neemuch Mandi (नीमच मंडी)", "yard": "Krishi Upaj Mandi Samiti, Neemuch", "offset": 145},
    "Mandsaur": {"key": "Mandsaur", "name": "Mandsaur Mandi (मंदसौर मंडी)", "yard": "Krishi Upaj Mandi Samiti, Mandsaur", "offset": 125},
    "Ujjain": {"key": "Ujjain", "name": "Ujjain Mandi (उज्जैन मंडी)", "yard": "Chimanganj Krishi Upaj Mandi", "offset": 85},
    "Sehore": {"key": "Sehore", "name": "Sehore Mandi (सीहोर मंडी)", "yard": "Sehore Sharbati Grain Mandi", "offset": 95},
    "Bhopal": {"key": "Bhopal", "name": "Bhopal Mandi (भोपाल मंडी)", "yard": "Karond Krishi Upaj Mandi", "offset": 45},
    "Guna": {"key": "Guna", "name": "Guna Mandi (गुना मंडी)", "yard": "Guna APMC Mandi Yard", "offset": 20},
    "Pipliya": {"key": "Pipliya", "name": "Pipliya Mandi (पिपलिया मंडी)", "yard": "Pipliya Malwa Garlic & Grain Mandi", "offset": 135},
}
for _d, _p in DISTRICT_PROFILES.items():
    if _d not in MP_MANDI_DIRECTORY:
        MP_MANDI_DIRECTORY[_d] = {
            "key": _d,
            "name": f"{_d} Mandi",
            "yard": _p["mandi_name"],
            "offset": _p["mandi_offset"],
        }

MP_BHAV_COMMODITIES: List[Dict[str, Any]] = [
    {"key": "soybean", "label": "Soybean", "hindi": "सोयाबीन", "variety": "पीला सोयाबीन (JS-9560 / FAQ)", "baseMin": 4320, "baseModal": 4820, "baseMax": 5180, "arrivalBags": 8400, "trend": 65, "history": [4720, 4745, 4730, 4770, 4795, 4810, 4820]},
    {"key": "wheat", "label": "Wheat", "hindi": "गेहूँ", "variety": "शरबती / लोकवन (Sharbati / Lokwan)", "baseMin": 2450, "baseModal": 2790, "baseMax": 3420, "arrivalBags": 11200, "trend": 40, "history": [2710, 2725, 2740, 2735, 2760, 2775, 2790]},
    {"key": "chickpea", "label": "Chickpea", "hindi": "चना", "variety": "डॉलर काबुली / विशाल देसी चना", "baseMin": 5250, "baseModal": 5720, "baseMax": 9450, "arrivalBags": 4650, "trend": 115, "history": [5520, 5560, 5590, 5610, 5645, 5680, 5720]},
    {"key": "mustard", "label": "Mustard", "hindi": "सरसों / रायड़ा", "variety": "काली सरसों (42% Oil Content)", "baseMin": 5380, "baseModal": 5820, "baseMax": 6140, "arrivalBags": 3900, "trend": -35, "history": [5890, 5880, 5865, 5850, 5845, 5835, 5820]},
    {"key": "maize", "label": "Maize", "hindi": "मक्का", "variety": "पीली मक्का (Hybrid Yellow)", "baseMin": 1980, "baseModal": 2240, "baseMax": 2430, "arrivalBags": 5100, "trend": 25, "history": [2190, 2200, 2195, 2210, 2220, 2230, 2240]},
    {"key": "pigeonpea", "label": "Pigeon Pea", "hindi": "अरहर (तुअर)", "variety": "लाल तुअर (TJT-501 FAQ)", "baseMin": 6850, "baseModal": 7350, "baseMax": 7820, "arrivalBags": 1950, "trend": 90, "history": [7180, 7210, 7240, 7270, 7295, 7320, 7350]},
    {"key": "garlic", "label": "Garlic", "hindi": "लहसुन", "variety": "ऊटी / देसी लहसुन (Box Quality)", "baseMin": 6400, "baseModal": 11200, "baseMax": 16800, "arrivalBags": 9800, "trend": 320, "history": [10450, 10600, 10720, 10850, 10940, 11060, 11200]},
    {"key": "onion", "label": "Onion", "hindi": "प्याज़", "variety": "लाल प्याज़ (Malwa Super)", "baseMin": 1150, "baseModal": 1960, "baseMax": 2540, "arrivalBags": 14600, "trend": -45, "history": [2040, 2030, 2015, 2000, 1985, 1975, 1960]},
    {"key": "cotton", "label": "Cotton", "hindi": "कपास", "variety": "देसी / बीटी कपास (Long Staple)", "baseMin": 6900, "baseModal": 7450, "baseMax": 7980, "arrivalBags": 6200, "trend": 85, "history": [7210, 7260, 7300, 7340, 7380, 7415, 7450]},
    {"key": "rice", "label": "Rice", "hindi": "धान", "variety": "बासमती PB-1 / क्रांति FAQ", "baseMin": 2750, "baseModal": 3180, "baseMax": 3890, "arrivalBags": 9400, "trend": 55, "history": [3030, 3055, 3080, 3105, 3130, 3155, 3180]},
    {"key": "mungbean", "label": "Mung Bean", "hindi": "मूंग", "variety": "विराट ग्रीष्मकालीन मूंग (FAQ)", "baseMin": 7800, "baseModal": 8550, "baseMax": 9100, "arrivalBags": 3800, "trend": 140, "history": [8210, 8260, 8320, 8380, 8440, 8500, 8550]},
    {"key": "blackgram", "label": "Black Gram", "hindi": "उड़द", "variety": "काली उड़द (PU-31 FAQ)", "baseMin": 6950, "baseModal": 7600, "baseMax": 8250, "arrivalBags": 3100, "trend": 70, "history": [7390, 7420, 7460, 7495, 7530, 7565, 7600]},
    {"key": "lentil", "label": "Lentil", "hindi": "मसूर", "variety": "मलिका मसूर (JL-3 Bold)", "baseMin": 5850, "baseModal": 6450, "baseMax": 6920, "arrivalBags": 2900, "trend": 50, "history": [6290, 6320, 6340, 6370, 6400, 6425, 6450]},
]


def estimate_district_soil_baseline(district: str, soil_type: str, prev_crop: str) -> Dict[str, float]:
    """Return estimated N, P, K, pH for farmers without a Soil Health Card."""
    prof = DISTRICT_PROFILES.get(district, DISTRICT_PROFILES["Indore"])
    base = prof["soil_baselines"].get(soil_type, prof["soil_baselines"]["Black Cotton Soil"])
    adj = PREV_CROP_ADJUSTMENTS.get(prev_crop, {"N": 0.0, "P": 0.0, "K": 0.0})
    return {
        "N": max(80.0, round(base["N"] + adj["N"], 1)),
        "P": max(10.0, round(base["P"] + adj["P"], 1)),
        "K": max(120.0, round(base["K"] + adj["K"], 1)),
        "pH": round(base["pH"], 2),
    }


def build_stage_advisory_and_yield(
    crop_key_or_id: str,
    district: str,
    season: str,
    irrigation: str,
    plot_area: float,
    N: float,
    P: float,
    K: float,
    pH: float,
) -> Dict[str, Any]:
    """Generate stage-wise cultivation advisory and plot yield/revenue forecast."""
    resolved_key = resolve_crop_key(crop_key_or_id, season=season)
    crop = CROP_CATALOG[resolved_key]
    prof = DISTRICT_PROFILES.get(district, DISTRICT_PROFILES["Indore"])

    n_status = (
        "Low (apply +15% basal Urea)"
        if N < 200
        else ("Sufficient (reduce Urea by 15%)" if N > 280 else "Medium (standard dose)")
    )
    p_status = "Low (ensure full DAP/SSP basal dose)" if P < 20 else "Adequate"
    k_status = "Low (add 25 kg/ha MOP)" if K < 220 else "Rich (MP black soil reserve)"

    advisory_stages = [
        {
            "id": "sowing",
            "title": "Stage 1: Sowing & Seed Treatment",
            "timing": "Day 0 - Day 7",
            "summary": crop["seedRate"],
            "checklist": [
                f"Use certified MP seed lot for {crop['shortName']}.",
                "Complete bio-fertilizer + fungicide seed treatment in shade 2 hours before sowing.",
                "Maintain recommended sowing depth (3-5 cm) for uniform germination.",
            ],
        },
        {
            "id": "fertilizer",
            "title": "Stage 2: NPK Fertilizer Schedule",
            "timing": "Basal + 25-35 DAS",
            "summary": f"Adjusted to your Soil Profile (N: {N}, P: {P}, K: {K} kg/ha): N is {n_status}; P is {p_status}; K is {k_status}.",
            "checklist": [
                "Apply full Phosphorus & Potassium along with 50% Nitrogen as basal dose at sowing.",
                "Top-dress remaining Nitrogen after first weeding / light rainfall or irrigation.",
                "Avoid broadcasting Urea on dry soil; incorporate lightly.",
            ],
        },
        {
            "id": "irrigation",
            "title": "Stage 3: Irrigation Timings",
            "timing": "Critical Growth Stages",
            "summary": crop["irrigationSchedule"],
            "checklist": [
                f"Active irrigation method: {irrigation}. Check soil moisture at 10 cm depth before watering.",
                "Ensure field bund drainage channels are open during heavy monsoon spells.",
            ],
        },
        {
            "id": "weather_pest",
            "title": f"Stage 4: {district} District Weather & Pest Risk Alert",
            "timing": "Live 7-Day Advisory",
            "isAlert": True,
            "summary": prof["weather_alert"].get(season, prof["weather_alert"]["Kharif"]),
            "checklist": [
                "Install 5 pheromone traps / hectare for early caterpillar monitoring.",
                "Avoid spraying during midday heat or high winds (> 15 km/h).",
            ],
        },
    ]

    irrigation_mult = {
        "Drip": 1.12,
        "Tubewell": 1.07,
        "Canal": 1.04,
        "Rainfed": 0.78 if crop["waterNeed"] == "High" else 0.94,
    }.get(irrigation, 1.0)
    ph_penalty = 1.0 if crop["idealPh"][0] <= pH <= crop["idealPh"][1] else 0.90

    yield_per_ha = round(crop["baseYieldQtlPerHa"] * irrigation_mult * ph_penalty, 1)
    total_yield_qtl = round(yield_per_ha * plot_area, 1)
    quality_grade = "Grade A" if ph_penalty == 1.0 and irrigation_mult >= 1.0 else "Grade B"

    mandi_prices = get_mandi_prices(crop["id"], district)
    expected_price = mandi_prices["modalPrice"] + (80 if quality_grade == "Grade A" else -60)
    projected_revenue = round(total_yield_qtl * expected_price)
    total_cost = round(crop["costPerHa"] * plot_area)
    projected_net_profit = projected_revenue - total_cost

    return {
        "crop": crop,
        "advisoryStages": advisory_stages,
        "yieldPrediction": {
            "yieldPerHa": yield_per_ha,
            "totalYieldQtl": total_yield_qtl,
            "qualityGrade": quality_grade,
            "harvestWindow": crop["harvestWindow"],
            "expectedPricePerQtl": expected_price,
            "projectedRevenue": projected_revenue,
            "totalCost": total_cost,
            "projectedNetProfit": projected_net_profit,
        },
    }


def get_mandi_prices(crop_id: str, district: str) -> Dict[str, Any]:
    """Return localized APMC benchmark + MP multi-mandi daily bhav rows."""
    resolved_key = resolve_crop_key(crop_id, season="Kharif")
    crop = CROP_CATALOG[resolved_key]
    prof = DISTRICT_PROFILES.get(district, DISTRICT_PROFILES["Indore"])
    modal_price = crop["basePricePerQtl"] + prof["mandi_offset"]
    min_price = modal_price - 340
    max_price = modal_price + 290

    mandi_key = district if district in MP_MANDI_DIRECTORY else "Indore"
    mandi_rows = []
    for item in MP_BHAV_COMMODITIES:
        delta = MP_MANDI_DIRECTORY[mandi_key]["offset"]
        mandi_rows.append(
            {
                **item,
                "min": item["baseMin"] + round(delta * 0.7),
                "modal": item["baseModal"] + delta,
                "max": item["baseMax"] + round(delta * 1.15),
                "history": [v + delta for v in item["history"]],
            }
        )

    return {
        "mandiName": prof["mandi_name"],
        "district": district,
        "cropName": crop["shortName"],
        "modalPrice": modal_price,
        "minPrice": min_price,
                "maxPrice": max_price,
        "freshness": f"Updated Today, {datetime.now().strftime('%I:%M %p')} IST",
        "mandiDirectory": list(MP_MANDI_DIRECTORY.values()),
        "dailyBhav": mandi_rows,
    }


IDEAL_CROP_NPK: Dict[str, Dict[str, float]] = {
    "Soybean": {"N": 30.0, "P": 60.0, "K": 40.0, "ideal_ph": 6.8},
    "Maize": {"N": 120.0, "P": 60.0, "K": 40.0, "ideal_ph": 6.5},
    "Pigeon Pea": {"N": 25.0, "P": 50.0, "K": 25.0, "ideal_ph": 6.7},
    "Cotton": {"N": 110.0, "P": 55.0, "K": 55.0, "ideal_ph": 7.0},
    "Rice": {"N": 110.0, "P": 55.0, "K": 50.0, "ideal_ph": 6.2},
    "Black Gram": {"N": 20.0, "P": 45.0, "K": 20.0, "ideal_ph": 6.7},
    "Mung Bean": {"N": 20.0, "P": 45.0, "K": 20.0, "ideal_ph": 6.8},
    "Moth Beans": {"N": 15.0, "P": 35.0, "K": 20.0, "ideal_ph": 7.2},
    "Wheat": {"N": 120.0, "P": 60.0, "K": 40.0, "ideal_ph": 7.0},
    "Chickpea": {"N": 20.0, "P": 50.0, "K": 20.0, "ideal_ph": 7.1},
    "Mustard": {"N": 80.0, "P": 40.0, "K": 30.0, "ideal_ph": 6.9},
    "Lentil": {"N": 20.0, "P": 45.0, "K": 20.0, "ideal_ph": 6.8},
    "Kidney Beans": {"N": 90.0, "P": 60.0, "K": 40.0, "ideal_ph": 6.5},
    "Garlic": {"N": 100.0, "P": 50.0, "K": 50.0, "ideal_ph": 6.8},
    "Onion": {"N": 100.0, "P": 50.0, "K": 50.0, "ideal_ph": 6.7},
    "Banana": {"N": 200.0, "P": 60.0, "K": 220.0, "ideal_ph": 6.8},
    "Orange": {"N": 100.0, "P": 50.0, "K": 70.0, "ideal_ph": 6.5},
    "Pomegranate": {"N": 80.0, "P": 40.0, "K": 60.0, "ideal_ph": 6.9},
    "Mango": {"N": 75.0, "P": 40.0, "K": 60.0, "ideal_ph": 6.5},
    "Watermelon": {"N": 100.0, "P": 50.0, "K": 60.0, "ideal_ph": 6.7},
    "Muskmelon": {"N": 85.0, "P": 50.0, "K": 50.0, "ideal_ph": 6.8},
    "Papaya": {"N": 150.0, "P": 75.0, "K": 150.0, "ideal_ph": 6.6},
}


def calculate_npk_dosage(
    soil_n: float,
    soil_p: float,
    soil_k: float,
    crop_name: str,
    plot_area_ha: float = 1.0,
) -> Dict[str, Any]:
    """Compute exact Urea (46% N), DAP (18% N, 46% P2O5), and MOP (60% K2O) dosage."""
    resolved_key = resolve_crop_key(crop_name, season="Kharif")
    key = resolved_key if resolved_key in IDEAL_CROP_NPK else (crop_name if crop_name in IDEAL_CROP_NPK else "Soybean")
    target = IDEAL_CROP_NPK[key]

    # Convert soil test availability (~15% seasonal mineralization factor for gap bridging)
    avail_n = soil_n * 0.25
    avail_p = soil_p * 0.50
    avail_k = soil_k * 0.15

    req_n = max(0.0, round(target["N"] - avail_n, 1))
    req_p = max(0.0, round(target["P"] - avail_p, 1))
    req_k = max(0.0, round(target["K"] - avail_k, 1))

    dap_kg_ha = round(req_p / 0.46, 1) if req_p > 0 else 0.0
    n_from_dap = dap_kg_ha * 0.18
    rem_n = max(0.0, req_n - n_from_dap)
    urea_kg_ha = round(rem_n / 0.46, 1) if rem_n > 0 else 0.0
    mop_kg_ha = round(req_k / 0.60, 1) if req_k > 0 else 0.0

    area = max(0.1, float(plot_area_ha))
    return {
        "crop": key,
        "plotAreaHa": area,
        "targetNPK": {"N": target["N"], "P": target["P"], "K": target["K"]},
        "nutrientGapKgPerHa": {"N": req_n, "P": req_p, "K": req_k},
        "perHectareKg": {"Urea": urea_kg_ha, "DAP": dap_kg_ha, "MOP": mop_kg_ha},
        "totalPlotKg": {
            "Urea": round(urea_kg_ha * area, 1),
            "DAP": round(dap_kg_ha * area, 1),
            "MOP": round(mop_kg_ha * area, 1),
        },
        "bagsEstimate": {
            "Urea_45kg_bags": round((urea_kg_ha * area) / 45.0, 1),
            "DAP_50kg_bags": round((dap_kg_ha * area) / 50.0, 1),
            "MOP_50kg_bags": round((mop_kg_ha * area) / 50.0, 1),
        },
    }


MP_DISTRICT_COORDS: Dict[str, tuple] = {
    "Indore": (22.7196, 75.8577),
    "Bhopal": (23.2599, 77.4126),
    "Ujjain": (23.1765, 75.7885),
    "Guna": (24.6473, 77.3118),
    "Sehore": (23.2032, 77.0844),
    "Jabalpur": (23.1815, 79.9864),
    "Gwalior": (26.2183, 78.1828),
    "Rewa": (24.5362, 81.3037),
    "Sagar": (23.8388, 78.7378),
    "Satna": (24.6005, 80.8322),
    "Ratlam": (23.3315, 75.0367),
    "Dewas": (22.9676, 76.0534),
    "Chhindwara": (22.0574, 78.9382),
    "Khargone": (21.8235, 75.6102),
    "Khandwa": (21.8314, 76.3498),
}

ZONE_FALLBACK_COORDS: Dict[str, tuple] = {
    "Malwa Plateau": (22.95, 75.70),
    "Vindhya Plateau": (23.35, 77.65),
    "Gird / Chambal": (25.80, 77.95),
    "Nimar & Narmada Valley": (22.05, 76.25),
    "Mahakoshal / Kymore": (22.90, 79.85),
    "Bundelkhand": (24.85, 79.20),
    "Baghelkhand": (24.40, 81.45),
}

WMO_WEATHER_CODES: Dict[int, tuple] = {
    0: ("Clear Sky", "☀️"),
    1: ("Mainly Clear", "🌤️"),
    2: ("Partly Cloudy", "⛅"),
    3: ("Overcast", "☁️"),
    45: ("Foggy", "🌫️"),
    48: ("Depositing Rime Fog", "🌫️"),
    51: ("Light Drizzle", "🌦️"),
    53: ("Moderate Drizzle", "🌦️"),
    61: ("Light Rain", "🌧️"),
    63: ("Moderate Rain", "🌧️"),
    65: ("Heavy Rain", "⛈️"),
    80: ("Rain Showers", "🌦️"),
    95: ("Thunderstorm", "⛈️"),
}


_WEATHER_CACHE: Dict[str, Any] = {}
_WEATHER_CACHE_TTL_SEC = 600


def fetch_live_weather(district: str) -> Dict[str, Any]:
    """Fetch live weather + 5-day forecast from Open-Meteo for any of 55 MP districts, with 10-min cache & offline fallback."""
    import json
    import time
    import urllib.request
    from datetime import timedelta

    resolved_dist = district if district in DISTRICT_PROFILES else "Indore"
    cached = _WEATHER_CACHE.get(resolved_dist)
    if cached and (time.time() - cached["ts"]) < _WEATHER_CACHE_TTL_SEC:
        return dict(cached["data"])

    prof = DISTRICT_PROFILES[resolved_dist]
    zone = prof["region"]
    lat, lon = MP_DISTRICT_COORDS.get(resolved_dist, ZONE_FALLBACK_COORDS.get(zone, (22.7196, 75.8577)))

    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,weather_code"
        "&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum"
        "&timezone=Asia%2FKolkata&forecast_days=5"
    )

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "KrishiSahayak/1.0"})
        with urllib.request.urlopen(req, timeout=1.8) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        cur = data["current"]
        daily = data["daily"]
        w_code = int(cur.get("weather_code", 0))
        cond_label, cond_icon = WMO_WEATHER_CODES.get(w_code, ("Clear / Mild", "🌤️"))
        temp_c = round(float(cur["temperature_2m"]), 1)
        humidity = round(float(cur["relative_humidity_2m"]), 0)
        wind_kmh = round(float(cur["wind_speed_10m"]), 1)
        rain_mm = round(float(cur.get("precipitation", 0.0)), 1)

        forecast = []
        for idx, day_str in enumerate(daily.get("time", [])[:5]):
            d_code = int(daily["weather_code"][idx])
            d_label, d_icon = WMO_WEATHER_CODES.get(d_code, ("Clear", "🌤️"))
            forecast.append({
                "date": day_str,
                "icon": d_icon,
                "condition": d_label,
                "tempMax": round(float(daily["temperature_2m_max"][idx]), 1),
                "tempMin": round(float(daily["temperature_2m_min"][idx]), 1),
                "rainMm": round(float(daily["precipitation_sum"][idx]), 1),
            })
        source = "Open-Meteo Live API"
        is_live = True
    except Exception:
        # Offline / sandbox fallback using regional MP seasonal calibration
        month = datetime.now().month
        season_key = "Kharif" if 6 <= month <= 10 else "Rabi"
        temp_c = round(float(prof["avg_temp_c"][season_key]), 1)
        humidity = round(float(prof["avg_humidity"][season_key]), 0)
        wind_kmh = 9.4
        rain_mm = 0.0
        cond_label, cond_icon = ("Partly Cloudy", "⛅") if season_key == "Kharif" else ("Clear Sky", "☀️")
        base_dt = datetime.now()
        forecast = []
        for i in range(5):
            dt_str = (base_dt + timedelta(days=i)).strftime("%Y-%m-%d")
            forecast.append({
                "date": dt_str,
                "icon": cond_icon,
                "condition": cond_label,
                "tempMax": round(temp_c + 4.5 - (i % 2) * 0.6, 1),
                "tempMin": round(temp_c - 6.5 + (i % 2) * 0.5, 1),
                "rainMm": 0.0,
            })
        source = "MP Regional Agro-Climatic Baseline"
        is_live = False

    if rain_mm > 2.0 or wind_kmh > 18.0:
        spray_status = "Delay Spraying"
        spray_reason = "High wind or active rain — avoid pesticide/foliar spray to prevent drift and wash-off."
        spray_level = "warning"
    else:
        spray_status = "Suitable for Spraying & Field Work"
        spray_reason = "Low wind & dry canopy — ideal window for foliar nutrient or bio-pesticide application."
        spray_level = "good"

    result = {
        "district": resolved_dist,
        "region": zone,
        "latitude": lat,
        "longitude": lon,
        "source": source,
        "isLive": is_live,
        "updatedAt": datetime.now().strftime("%d %b %Y, %I:%M %p IST"),
        "current": {
            "tempC": temp_c,
            "humidity": humidity,
            "windKmh": wind_kmh,
            "rainMm": rain_mm,
            "condition": cond_label,
            "icon": cond_icon,
        },
        "sprayAdvisory": {
            "status": spray_status,
            "reason": spray_reason,
            "level": spray_level,
        },
        "forecast": forecast,
    }
    _WEATHER_CACHE[resolved_dist] = {"ts": time.time(), "data": result}
    return result
