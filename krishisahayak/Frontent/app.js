/**
 * KrishiSahayak — Integrated Smart Assistance Portal for Farmers (Madhya Pradesh)
 * Modular ES6+ Frontend Application with Single-Flag Mock / FastAPI Backend Switch
 */

/* ==========================================================================
   1. CONFIGURATION & API SERVICE LAYER
   ========================================================================== */
const USE_MOCK_API = false;
const API_BASE_URL =
  window.location.protocol.startsWith("http") && window.location.port === "8000"
    ? `${window.location.origin}/api`
    : `http://${window.location.hostname || "127.0.0.1"}:8000/api`;
const CONFIDENCE_THRESHOLD = 0.60;
const SESSION_STORAGE_KEY = "krishisahayak_session_v1";

/**
 * Custom API error carrying structured FastAPI Quarantine / HTTP details.
 */
class ApiHttpError extends Error {
  constructor(status, message, code = null, requestId = null) {
    super(message);
    this.status = status;
    this.code = code;
    this.request_id = requestId;
  }
}

/**
 * Execute FastAPI fetch (or mock fallback when USE_MOCK_API === true).
 */
async function apiRequest(endpoint, options = {}, mockResolver = null) {
  if (USE_MOCK_API && mockResolver) {
    await new Promise((resolve) => setTimeout(resolve, 220));
    return mockResolver();
  }

  const isFormData = options.body instanceof FormData;
  const headers = isFormData
    ? { ...(options.headers || {}) }
    : { "Content-Type": "application/json", ...(options.headers || {}) };

  const response = await fetch(`${API_BASE_URL}${endpoint}`, {
    ...options,
    headers,
  });

  if (!response.ok) {
    let errMsg = `API Error (${response.status})`;
    let errCode = `HTTP_${response.status}`;
    let reqId = null;
    try {
      const errData = await response.json();
      if (errData && typeof errData.detail === "object" && errData.detail !== null) {
        errCode = errData.detail.code || errData.detail.error_code || errCode;
        reqId = errData.detail.request_id || null;
        errMsg = errData.detail.message || errMsg;
      } else if (errData && errData.detail) {
        errMsg = String(errData.detail);
      } else if (errData && errData.message) {
        errMsg = errData.message;
      }
    } catch (_) {
      // ignore parse failure
    }
    throw new ApiHttpError(response.status, errMsg, errCode, reqId);
  }
  return response.json();
}

/**
 * 1) Authentication & Registration Service (POST /api/login, POST /api/register)
 */
async function loginAPI(payload) {
  const endpoint = payload.mode === "register" ? "/register" : "/login";
  return apiRequest(
    endpoint,
    {
      method: "POST",
      body: JSON.stringify(payload),
    },
    () => ({
      success: true,
      token: "mock-jwt",
      user: {
        farmer_id: "1",
        name: payload.name || "Ramesh Patel",
        identifier: payload.mobile || payload.identifier || "9876543210",
        role: payload.role || "farmer",
        district: payload.district || "Indore",
      },
    })
  );
}

/**
 * 2) Soil Health Card OCR Service (POST /api/shc-ocr)
 */
async function shcOcrAPI(file, district) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("district", district);
  return apiRequest("/shc-ocr", { method: "POST", body: formData });
}

/**
 * 3) AI Crop Recommendation Service (POST /api/recommend-crop)
 */
async function recommendCropAPI(soilProfile) {
  const modelSelectEl = document.getElementById("cropModelSelect");
  const modelName = (modelSelectEl && modelSelectEl.value) || state.selectedModel || "ensemble";
  const userIdent =
    soilProfile.userIdentifier ||
    (state.user && (state.user.identifier || state.user.farmer_id)) ||
    "anonymous";
  const farmerId = soilProfile.farmer_id || (state.user && state.user.farmer_id) || "1";
  return apiRequest(
    "/recommend-crop",
    {
      method: "POST",
      body: JSON.stringify({
        ...soilProfile,
        userIdentifier: userIdent,
        farmer_id: farmerId,
        model_name: modelName,
      }),
    },
    () => computeMockCropRecommendations(soilProfile)
  );
}

async function getProfileByIdAPI(profileId, modelName = "ensemble") {
  return apiRequest(`/profile/${profileId}?include_recommendations=true&model_name=${encodeURIComponent(modelName)}`, {
    method: "GET",
  });
}

async function getLatestUserProfileAPI(identifier, modelName = "ensemble") {
  return apiRequest(
    `/user/latest-profile/${encodeURIComponent(identifier)}?include_recommendations=true&model_name=${encodeURIComponent(modelName)}`,
    { method: "GET" }
  );
}

/**
 * 4) Select Crop Persistence Service (POST /api/select-crop/{profile_id})
 */
async function selectCropAPI(profileId, cropName) {
  return apiRequest(`/select-crop/${profileId}`, {
    method: "POST",
    body: JSON.stringify({ crop: cropName }),
  });
}

/**
 * 5) Leaf Disease & Pest Detection Service (POST /api/detect-disease)
 */
async function detectDiseaseAPI(payload) {
  const leafCropEl = document.getElementById("leafCropSelect");
  const selectedLeafCrop = (leafCropEl && leafCropEl.value) || (state.selectedCrop && state.selectedCrop.shortName) || "Soybean";
  if (payload.file) {
    const formData = new FormData();
    formData.append("file", payload.file);
    formData.append("crop", selectedLeafCrop);
    return apiRequest("/detect-disease", { method: "POST", body: formData });
  }

  return apiRequest(
    "/detect-disease",
    { method: "POST", body: JSON.stringify({ ...payload, crop: selectedLeafCrop }) },
    () => computeMockDiseaseDetection(payload)
  );
}

/**
 * 6) Stage-Wise Advisory & Yield Services (GET /api/advisory/{id}, GET /api/yield/{id})
 */
async function getAdvisoryByProfileAPI(profileId) {
  return apiRequest(`/advisory/${profileId}`, { method: "GET" });
}

async function getYieldByProfileAPI(profileId) {
  return apiRequest(`/yield/${profileId}`, { method: "GET" });
}

async function getAdvisoryAndYieldAPI(payload) {
  return apiRequest(
    "/advisory-and-yield",
    {
      method: "POST",
      body: JSON.stringify(payload),
    },
    () => computeMockAdvisoryAndYield(payload)
  );
}

/**
 * 7) Localized e-Mandi Crop Prices Service (GET /api/emandi/{district}/{crop})
 */
async function getMandiPricesAPI(payload) {
  const district = encodeURIComponent(payload.district || "Indore");
  const crop = encodeURIComponent(payload.cropId || "soybean");
  return apiRequest(
    `/emandi/${district}/${crop}`,
    { method: "GET" },
    () => computeMockMandiData(payload)
  );
}

/**
 * 8) Marketplace Listing, Bidding & Post-Harvest Feedback Services
 */
async function submitListingAPI(payload) {
  return apiRequest("/marketplace/list", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

async function getMarketplaceListingsAPI() {
  return apiRequest("/marketplace/listings", { method: "GET" });
}

async function placeBidAPI(payload) {
  return apiRequest("/marketplace/bid", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

async function acceptBidAPI(bidId) {
  return apiRequest(`/marketplace/accept-bid/${bidId}`, { method: "POST" });
}

async function submitFeedbackAPI(payload) {
  return apiRequest("/feedback", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

/**
 * 9) Admin Overview Telemetry Service (GET /api/admin/overview)
 */
async function getAdminOverviewAPI() {
  return apiRequest("/admin/overview", { method: "GET" });
}

/* ==========================================================================
   2. BILINGUAL I18N DICTIONARY (English / हिंदी)
   ========================================================================== */
const I18N = {
  en: {
    brandSubtitle: "Easy Farming Help for Madhya Pradesh Villages",
    logoutBtn: "Logout",
    authBadge: "Madhya Pradesh Kisan Portal",
    authHeroTitle: "Right Crop, Leaf Care & Today's Mandi Price — In Easy Steps",
    authHeroDesc:
      "Simple farming help for all 55 districts of Madhya Pradesh in English, हिंदी, and Hinglish.",
    heroStep1Title: "Tell Us About Your Farm",
    heroStep1Desc: "Select your district, soil type, or Soil Card photo.",
    heroStep2Title: "Pick Best Crop & Check Leaves",
    heroStep2Desc: "See profit per hectare, spray advice & leaf disease check.",
    heroStep3Title: "See Today's Mandi Bhav",
    heroStep3Desc: "Compare nearby mandi crop prices in one tap.",
    authSupport: "Kisan Helpline: 1800-180-1551",
    demoQuickLabel: "Easy Start (No Typing Needed)",
    demoQuickDesc: "Tap once to open Demo Farmer account",
    demoLoginBtn: "1-Tap Farmer Demo (Ramesh Patel)",
    tabLogin: "Login",
    tabRegister: "New Registration",
    selectRoleLabel: "Select Your Role",
    roleFarmer: "Farmer",
    roleAdmin: "Admin",
    fullNameLabel: "Full Name",
    districtLabel: "MP District",
    identifierLabel: "Mobile Number (10 digits) or Email",
    passwordLabel: "Password",
    loginSubmitBtn: "Login to KrishiSahayak",
    registerSubmitBtn: "Create Account & Continue",
    demoCredsHint: "Demo Farmer: 9876543210 / farmer123 • Admin: admin@krishi.in / admin123",
    profileSubtitle: "My Farm Profile",
    chipDistrict: "District:",
    chipPlotArea: "Farm Size:",
    chipSeason: "Season:",
    chipCrop: "Crop:",
    lifecycleProgressTitle: "Step Progress (6 Steps)",
    tab1Heading: "1. Your Farm & Soil Details",
    tab1Subheading: "Fill your district, farm size, and soil details in 1 minute.",
    strictValidationBadge: "Safe Input Check Active",
    farmDetailsTitle: "Farm & Season Details",
    plotAreaLabel: "Farm Size (in Hectares) *",
    plotAreaHelp: "1 Hectare ≈ 2.47 Acres / ~4 Bigha (MP standard)",
    mpDistrictLabel: "Madhya Pradesh District *",
    irrigationLabel: "Water / Irrigation Source *",
    seasonLabel: "Crop Season *",
    seasonKharif: "Kharif (खरीफ)",
    seasonRabi: "Rabi (रबी)",
    seasonZaid: "Zaid (जायद)",
    soilMethodTitle: "How do you want to enter soil info?",
    soilModeOcr: "Photo of Soil Card",
    soilModeManual: "Enter Soil Numbers",
    soilModeEasy: "I Don't Have a Soil Card",
    soilDropText: "Upload or take photo of Soil Health Card",
    soilDropHint: "Accepts JPG / PNG photo • Or use the sample Soil Card below",
    scanOcrBtn: "Read Card Numbers (Scan)",
    shcHelperTitle: "📖 Need help? Where to read N, P, K & pH on Govt. Soil Health Card (मृदा स्वास्थ्य कार्ड)",
    easyModeAmberBadge: "Estimated from District Soil Type — Get a Soil Test at your nearest KVK for exact results",
    soilTypeLabel: "Select Your Soil Type *",
    prevCropLabel: "Previous Crop Grown *",
    tab1FooterNote: "Simple step: Fill details above and tap to see best crops for your farm.",
    tab1SubmitBtn: "Find Best Crops for My Farm →",
    cropGoalPrompt: "🎯 Which type of crop do you prefer?",
    showFruitsCashLabel: "Show Fruits & Cash Crops too",
    catAll: "All Crops",
    catGrains: "🌾 Grains",
    catPulses: "🫘 Pulses & Oilseeds",
    catCash: "💰 Cash & Spices",
    catFruits: "🍊 Fruits & Veg",
    sortMatch: "Sort: Best Match (%)",
    sortProfit: "Sort: Highest Profit (₹/ha)",
    sortCost: "Sort: Lowest Expense",
    sortWater: "Sort: Less Water Needed",
    noCropTitle: "No Crop Selected Yet",
    tab3NoCropDesc: "Please choose a crop in Step 2 to view sowing and fertilizer advice.",
    tab5NoCropDesc: "Choose a crop in Step 2 to see harvest quintals and expected profit.",
    goChooseCropBtn: "Go to Best Crops →",
    refreshWeatherBtn: "↻ Refresh Weather",
    listenBtn: "Listen (Voice)",
    listenShortBtn: "Listen",
    farmerMitraName: "Kisan Mitra",
    farmerVoiceLangLabel: "English Voice",
    farmerTapToListen: "Tap to Listen",
    farmerSpeaking: "Speaking...",
    stopVoiceBtn: "⏹ Stop",
    backToCropsBtn: "← Back to Best Crops",
    backToCareBtn: "← Back to Crop Care",
    nextLeafBtn: "Next: 4. Leaf Doctor →",
    nextProfitBtn: "Next: 5. Harvest Profit →",
    browseLeafBtn: "Select JPEG / PNG File",
    lblBestChoice: "⭐ Best Choice",
    lblTopOption: "Top Option",
    lblOption: "Option",
    lblSuitable: "% Suitable",
    lblExpProfit: "Expected Profit",
    lblFarmCost: "Farming Cost",
    lblWater: "Water",
    lblFertDetails: "🌱 Fertilizer & Soil Details",
    lblChooseCropBtn: "Choose This Crop →",
    lblChosenBtn: "✓ Chosen — See Crop Care →",
    lblCropOptions: "Crop Options",
    lblMarkDone: "Mark Done",
    lblCompleted: "Completed",
    lblStagesDone: "Stages Completed",
    lblPredYield: "Predicted Total Yield",
    lblQualGrade: "Expected Quality Grade",
    lblHarvWindow: "Estimated Harvest Window",
    lblNetProfit: "Projected Net Profit",
    lblCheckMandiTitle: "Check Today's MP Mandi Rates",
    lblCheckMandiBtn: "Check Live e-Mandi Crop Prices →",
    lblTemp: "Temperature",
    lblHumid: "Humidity",
    lblWind: "Wind Speed",
    lblRain: "Rainfall",
    lblSprayTitle: "Field & Spray Suitability:",
    tab2Heading: "2. Best Crops for Your Farm",
    tab2Subheading: "Easy-to-compare crop profit, water need, and soil suitability.",
    tab3Heading: "3. Step-by-Step Crop Care & Weather",
    tab3Subheading: "Simple sowing, fertilizer, watering schedule and today's spray safety.",
    tab4Heading: "4. Leaf Doctor (Check Crop Disease)",
    tab4Subheading: "Upload a photo of a damaged leaf to get instant organic & spray advice.",
    leafUploadTitle: "Upload Leaf Photo",
    leafDropText: "Tap here to choose leaf photo",
    leafDropHint: "Accepts JPEG or PNG leaf photos only.",
    sampleLeafTitle: "Or Try Sample Leaf Photos",
    diseaseEmptyTitle: "Ready for Leaf Check",
    diseaseEmptyDesc: "Upload a leaf photo or tap any sample leaf photo on the left to see remedy steps.",
    tab5Heading: "5. Expected Harvest & Profit",
    tab5Subheading: "Total quintals expected from your farm, crop grade and net profit.",
    tab6Heading: "6. Today's MP Mandi Bhav",
    tab6Subheading: "Daily mandi rates (₹/Quintal), best mandi comparison and 7-day price trend.",
    mpBhavBannerTitle: "🏛️ मध्य प्रदेश ताजा मंडी भाव (Daily Mandi Rates)",
    mpBhavBannerSub: "Select a mandi below to view today's Min, Max & Modal prices (₹/Quintal)",
    selectMandiLabel: "Select MP Mandi (मंडी चुनें)",
    tabs: [
      { id: 1, short: "Farm & Soil", full: "1. Farm & Soil" },
      { id: 2, short: "Best Crops", full: "2. Best Crops" },
      { id: 3, short: "Crop Care", full: "3. Crop Care" },
      { id: 4, short: "Leaf Doctor", full: "4. Leaf Doctor" },
      { id: 5, short: "Profit", full: "5. Harvest Profit" },
      { id: 6, short: "Mandi Bhav", full: "6. Mandi Bhav" },
    ],
  },
  hi: {
    brandSubtitle: "मध्य प्रदेश के गाँवों के किसानों के लिए सरल कृषि सहायता",
    logoutBtn: "लॉगआउट",
    authBadge: "मध्य प्रदेश किसान पोर्टल",
    authHeroTitle: "सही फसल, पत्ती जांच और आज का मंडी भाव — आसान चरणों में",
    authHeroDesc:
      "मध्य प्रदेश के सभी 55 जिलों के किसानों के लिए सरल सहायता — English, हिंदी और Hinglish में।",
    heroStep1Title: "अपने खेत की जानकारी भरें",
    heroStep1Desc: "अपना जिला, मिट्टी का प्रकार या मृदा कार्ड फोटो चुनें।",
    heroStep2Title: "अच्छी फसल और पत्ती जांच देखें",
    heroStep2Desc: "प्रति हेक्टेयर मुनाफा, खाद सलाह और रोग पहचान पाएं।",
    heroStep3Title: "आज का मंडी भाव देखें",
    heroStep3Desc: "एक क्लिक में पास की मंडियों के ताजा भाव की तुलना करें।",
    authSupport: "किसान हेल्पलाइन: 1800-180-1551",
    demoQuickLabel: "बिना टाइप किए शुरू करें",
    demoQuickDesc: "एक टैप में डेमो किसान खाता खोलें",
    demoLoginBtn: "1-टैप डेमो किसान (रमेश पटेल)",
    tabLogin: "लॉगिन",
    tabRegister: "नया पंजीकरण",
    selectRoleLabel: "अपनी भूमिका चुनें",
    roleFarmer: "किसान",
    roleAdmin: "एडमिन",
    fullNameLabel: "पूरा नाम",
    districtLabel: "म.प्र. जिला",
    identifierLabel: "मोबाइल नंबर (10 अंक) या ईमेल",
    passwordLabel: "पासवर्ड",
    loginSubmitBtn: "कृषिसहायक में लॉगिन करें",
    registerSubmitBtn: "खाता बनाएं और आगे बढ़ें",
    demoCredsHint: "डेमो किसान: 9876543210 / farmer123 • एडमिन: admin@krishi.in / admin123",
    profileSubtitle: "मेरा खेत प्रोफ़ाइल",
    chipDistrict: "जिला:",
    chipPlotArea: "खेत:",
    chipSeason: "मौसम:",
    chipCrop: "फसल:",
    lifecycleProgressTitle: "प्रगति (6 आसान चरण)",
    tab1Heading: "1. अपने खेत और मिट्टी की जानकारी",
    tab1Subheading: "अपना जिला, खेत का क्षेत्रफल और मिट्टी की जानकारी 1 मिनट में भरें।",
    strictValidationBadge: "सुरक्षित डेटा जांच सक्रिय",
    farmDetailsTitle: "खेत और मौसम की जानकारी",
    plotAreaLabel: "खेत का क्षेत्रफल (हेक्टेयर में) *",
    plotAreaHelp: "1 हेक्टेयर ≈ 2.47 एकड़ / ~4 बीघा (म.प्र. मानक)",
    mpDistrictLabel: "मध्य प्रदेश जिला *",
    irrigationLabel: "पानी / सिंचाई का साधन *",
    seasonLabel: "फसल का मौसम *",
    seasonKharif: "खरीफ (Kharif)",
    seasonRabi: "रबी (Rabi)",
    seasonZaid: "जायद (Zaid)",
    soilMethodTitle: "मिट्टी की जानकारी कैसे दें?",
    soilModeOcr: "मृदा कार्ड फोटो डालें",
    soilModeManual: "मिट्टी के नंबर लिखें",
    soilModeEasy: "मेरे पास कार्ड नहीं है",
    soilDropText: "मृदा स्वास्थ्य कार्ड की फोटो यहाँ डालें या चुनें",
    soilDropHint: "JPG / PNG फोटो मान्य • या नीचे दिए सैंपल कार्ड का उपयोग करें",
    scanOcrBtn: "कार्ड से नंबर पढ़ें (स्कैन)",
    shcHelperTitle: "📖 मदद चाहिए? सरकारी मृदा स्वास्थ्य कार्ड में नंबर कहाँ देखें",
    easyModeAmberBadge: "जिले की मिट्टी से अनुमानित — सटीक जांच के लिए नजदीकी KVK जाएं",
    soilTypeLabel: "अपनी मिट्टी चुनें *",
    prevCropLabel: "पिछली बोई गई फसल *",
    tab1FooterNote: "आसान चरण: जानकारी भरें और नीचे बटन दबाकर सही फसलें देखें।",
    tab1SubmitBtn: "मेरे खेत के लिए अच्छी फसलें देखें →",
    cropGoalPrompt: "🎯 आप किस तरह की फसल उगाना चाहते हैं?",
    showFruitsCashLabel: "फल और नकदी फसलें भी दिखाएं",
    catAll: "सभी फसलें",
    catGrains: "🌾 अनाज",
    catPulses: "🫘 दलहन व तिलहन",
    catCash: "💰 नकदी व मसाले",
    catFruits: "🍊 फल व सब्जियां",
    sortMatch: "क्रम: सबसे उपयुक्त (%)",
    sortProfit: "क्रम: सबसे ज्यादा मुनाफा (₹/हे.)",
    sortCost: "क्रम: कम लागत",
    sortWater: "क्रम: कम पानी वाली",
    noCropTitle: "अभी कोई फसल नहीं चुनी गई",
    tab3NoCropDesc: "बुवाई और खाद सलाह देखने के लिए चरण 2 में जाकर कोई फसल चुनें।",
    tab5NoCropDesc: "कुल पैदावार और मुनाफा देखने के लिए चरण 2 में जाकर फसल चुनें।",
    goChooseCropBtn: "फसल चुनने जाएं →",
    refreshWeatherBtn: "↻ मौसम ताज़ा करें",
    listenBtn: "सुनें (आवाज़)",
    listenShortBtn: "सुनें",
    farmerMitraName: "किसान मित्र",
    farmerVoiceLangLabel: "हिंदी आवाज़",
    farmerTapToListen: "सुनने के लिए दबाएं",
    farmerSpeaking: "बोल रहे हैं...",
    stopVoiceBtn: "⏹ रोकें",
    backToCropsBtn: "← फसलों पर वापस जाएं",
    backToCareBtn: "← फसल देखभाल पर जाएं",
    nextLeafBtn: "आगे: 4. पत्ती डॉक्टर →",
    nextProfitBtn: "आगे: 5. उपज व मुनाफा →",
    browseLeafBtn: "फोटो चुनें (JPEG / PNG)",
    lblBestChoice: "⭐ सबसे अच्छा विकल्प",
    lblTopOption: "बेहतर विकल्प",
    lblOption: "विकल्प",
    lblSuitable: "% उपयुक्त",
    lblExpProfit: "अनुमानित मुनाफा",
    lblFarmCost: "खेती लागत",
    lblWater: "पानी",
    lblFertDetails: "🌱 खाद और मिट्टी विवरण",
    lblChooseCropBtn: "यह फसल चुनें →",
    lblChosenBtn: "✓ चुनी गई — सलाह देखें →",
    lblCropOptions: "फसल विकल्प",
    lblMarkDone: "पूर्ण करें",
    lblCompleted: "पूर्ण हुआ",
    lblStagesDone: "चरण पूर्ण",
    lblPredYield: "अनुमानित कुल उपज",
    lblQualGrade: "अनुमानित गुणवत्ता ग्रेड",
    lblHarvWindow: "कटाई का समय",
    lblNetProfit: "अनुमानित शुद्ध मुनाफा",
    lblCheckMandiTitle: "आज के म.प्र. मंडी भाव देखें",
    lblCheckMandiBtn: "ताज़ा ई-मंडी फसल भाव देखें →",
    lblTemp: "तापमान",
    lblHumid: "नमी",
    lblWind: "हवा की गति",
    lblRain: "बारिश",
    lblSprayTitle: "खेत व छिड़काव स्थिति:",
    tab2Heading: "2. आपके खेत के लिए सबसे अच्छी फसलें",
    tab2Subheading: "फसल की कमाई, लागत और पानी की जरूरत को आसानी से तुलना करें।",
    tab3Heading: "3. फसल देखभाल और आज का मौसम",
    tab3Subheading: "बुवाई, खाद, सिंचाई समय और दवा छिड़काव की सरल सलाह।",
    tab4Heading: "4. पत्ती डॉक्टर (रोग व कीट जांच)",
    tab4Subheading: "खराब पत्ती की फोटो डालें और देशी व दवा उपचार के आसान उपाय जानें।",
    leafUploadTitle: "पत्ती की फोटो डालें",
    leafDropText: "पत्ती की फोटो चुनने के लिए यहाँ दबाएं",
    leafDropHint: "केवल JPEG या PNG फोटो अपलोड करें।",
    sampleLeafTitle: "या सैंपल पत्ती फोटो से जांचें",
    diseaseEmptyTitle: "पत्ती जांच के लिए तैयार",
    diseaseEmptyDesc: "बायीं ओर पत्ती की फोटो डालें या किसी सैंपल कार्ड पर क्लिक करें।",
    tab5Heading: "5. अनुमानित उपज और मुनाफा",
    tab5Subheading: "आपके खेत से कुल क्विंटल पैदावार और अनुमानित शुद्ध कमाई।",
    tab6Heading: "6. आज का म.प्र. मंडी भाव",
    tab6Subheading: "दैनिक मंडी भाव (₹/क्विंटल), मंडियों की तुलना और 7-दिन का ट्रेंड।",
    mpBhavBannerTitle: "🏛️ मध्य प्रदेश ताजा मंडी भाव (दैनिक मंडी दरें)",
    mpBhavBannerSub: "न्यूनतम, अधिकतम और मॉडल भाव देखने के लिए नीचे मंडी चुनें",
    selectMandiLabel: "म.प्र. मंडी चुनें (Select MP Mandi)",
    tabs: [
      { id: 1, short: "खेत/मिट्टी", full: "1. खेत व मिट्टी" },
      { id: 2, short: "फसल चुनें", full: "2. अच्छी फसलें" },
      { id: 3, short: "देखभाल", full: "3. फसल देखभाल" },
      { id: 4, short: "पत्ती जांच", full: "4. पत्ती डॉक्टर" },
      { id: 5, short: "मुनाफा", full: "5. उपज व मुनाफा" },
      { id: 6, short: "मंडी भाव", full: "6. मंडी भाव" },
    ],
  },
  hinglish: {
    brandSubtitle: "MP ke Gaon ke Kisanon ke liye Aasan Kheti Sahayata",
    logoutBtn: "Logout",
    authBadge: "Madhya Pradesh Kisan Portal",
    authHeroTitle: "Sahi Fasal, Patti Janch aur Aaj ka Mandi Bhav — Aasan Steps Me",
    authHeroDesc:
      "MP ke sabhi 55 districts ke kisanon ke liye aasan madad — English, हिंदी aur Hinglish me.",
    heroStep1Title: "Apne Khet ki Jankari Bharein",
    heroStep1Desc: "Apna zila, mitti ka prakar ya Soil Card photo chunein.",
    heroStep2Title: "Acchi Fasal & Patti Janch Dekhein",
    heroStep2Desc: "Munafa, khad ki salah aur patti rog ka ilaj paayein.",
    heroStep3Title: "Aaj ka Mandi Bhav Dekhein",
    heroStep3Desc: "Ek click me paas ki mandiyon ke taaza rate compare karein.",
    authSupport: "Kisan Helpline: 1800-180-1551",
    demoQuickLabel: "Bina Typing Ke Shuru Karein",
    demoQuickDesc: "Ek tap me Demo Kisan account kholein",
    demoLoginBtn: "1-Tap Demo Kisan (Ramesh Patel)",
    tabLogin: "Login Karein",
    tabRegister: "Naya Account",
    selectRoleLabel: "Apna Role Chunein",
    roleFarmer: "Kisan (Farmer)",
    roleAdmin: "Admin",
    fullNameLabel: "Poora Naam",
    districtLabel: "MP Zila (District)",
    identifierLabel: "Mobile Number (10 digit) ya Email",
    passwordLabel: "Password",
    loginSubmitBtn: "Portal me Login Karein",
    registerSubmitBtn: "Account Banayein & Aage Badhein",
    demoCredsHint: "Demo Kisan: 9876543210 / farmer123 • Admin: admin@krishi.in / admin123",
    profileSubtitle: "Mera Khet Profile",
    chipDistrict: "Zila:",
    chipPlotArea: "Khet:",
    chipSeason: "Season:",
    chipCrop: "Fasal:",
    lifecycleProgressTitle: "Step Progress (6 Steps)",
    tab1Heading: "1. Khet aur Mitti ki Jankari",
    tab1Subheading: "Apna zila, khet ka area aur mitti ki jankari 1 minute me bharein.",
    strictValidationBadge: "Safe Input Check Active",
    farmDetailsTitle: "Khet aur Season Details",
    plotAreaLabel: "Khet ka Area (Hectares me) *",
    plotAreaHelp: "1 Hectare ≈ 2.47 Acre / ~4 Bigha (MP standard)",
    mpDistrictLabel: "Madhya Pradesh Zila *",
    irrigationLabel: "Sinchai (Pani) ka Sadhan *",
    seasonLabel: "Fasal ka Season *",
    seasonKharif: "Kharif (खरीफ)",
    seasonRabi: "Rabi (रबी)",
    seasonZaid: "Zaid (जायद)",
    soilMethodTitle: "Mitti ki jankari kaise dena chahenge?",
    soilModeOcr: "Soil Card Photo Dalein",
    soilModeManual: "Number Khud Bharein",
    soilModeEasy: "Mere Paas Card Nahi Hai",
    soilDropText: "Soil Health Card ki photo yahan dalein ya tap karein",
    soilDropHint: "Sirf JPG / PNG photo • Ya niche sample card use karein",
    scanOcrBtn: "Card se Number Padhein (Scan)",
    shcHelperTitle: "📖 Madad chahiye? Sarkari Soil Card par N, P, K aur pH kahan dekhein",
    easyModeAmberBadge: "Zile ki mitti se anumanit — sahi janch ke liye nazdiki KVK jayein",
    soilTypeLabel: "Apni Mitti Chunein *",
    prevCropLabel: "Pichhli Fasal *",
    tab1FooterNote: "Aasan step: Upar jankari bharein aur acchi fasalein dekhne ke liye button dabayein.",
    tab1SubmitBtn: "Khet ke Liye Best Fasalein Dekhein →",
    cropGoalPrompt: "🎯 Aap kis type ki fasal chahate hain?",
    showFruitsCashLabel: "Phal aur Cash Crops bhi dikhayein",
    catAll: "Sabhi Fasalein",
    catGrains: "🌾 Anaj",
    catPulses: "🫘 Dalhan & Tilhan",
    catCash: "💰 Cash & Masale",
    catFruits: "🍊 Phal & Sabzi",
    sortMatch: "Sort: Sabse Sahi (%)",
    sortProfit: "Sort: Zyada Munafa (₹/ha)",
    sortCost: "Sort: Kam Kharch",
    sortWater: "Sort: Kam Pani",
    noCropTitle: "Abhi Koi Fasal Nahi Chuni",
    tab3NoCropDesc: "Buvai aur khad salah ke liye Step 2 me koi fasal chunein.",
    tab5NoCropDesc: "Kul upaj aur munafa dekhne ke liye Step 2 me fasal chunein.",
    goChooseCropBtn: "Best Fasalein Dekhein →",
    refreshWeatherBtn: "↻ Mausam Refresh Karein",
    listenBtn: "Sunein (Voice)",
    listenShortBtn: "Sunein",
    farmerMitraName: "Kisan Mitra",
    farmerVoiceLangLabel: "Hinglish Voice",
    farmerTapToListen: "Sunne ke liye tap karein",
    farmerSpeaking: "Bol rahe hain...",
    stopVoiceBtn: "⏹ Rokein",
    backToCropsBtn: "← Fasalon par Wapas Jayein",
    backToCareBtn: "← Fasal Salah par Jayein",
    nextLeafBtn: "Aage: 4. Patti Doctor →",
    nextProfitBtn: "Aage: 5. Upaj & Munafa →",
    browseLeafBtn: "Photo Chunein (JPEG / PNG)",
    lblBestChoice: "⭐ Sabse Best Option",
    lblTopOption: "Accha Option",
    lblOption: "Option",
    lblSuitable: "% Sahi Match",
    lblExpProfit: "Anumanit Munafa",
    lblFarmCost: "Kheti Kharch",
    lblWater: "Pani",
    lblFertDetails: "🌱 Khad aur Mitti Details",
    lblChooseCropBtn: "Ye Fasal Chunein →",
    lblChosenBtn: "✓ Chuni Gayi — Salah Dekhein →",
    lblCropOptions: "Fasal Options",
    lblMarkDone: "Done Karein",
    lblCompleted: "Complete Hua",
    lblStagesDone: "Steps Poore",
    lblPredYield: "Anumanit Kul Upaj",
    lblQualGrade: "Quality Grade",
    lblHarvWindow: "Katai ka Samay",
    lblNetProfit: "Anumanit Shuddh Munafa",
    lblCheckMandiTitle: "Aaj ka MP Mandi Bhav Dekhein",
    lblCheckMandiBtn: "Taaza e-Mandi Fasal Bhav Dekhein →",
    lblTemp: "Tapman",
    lblHumid: "Nami (Humidity)",
    lblWind: "Hawa ki Speed",
    lblRain: "Barish",
    lblSprayTitle: "Khet & Spray Sthiti:",
    tab2Heading: "2. Khet ke Liye Sabse Acchi Fasalein",
    tab2Subheading: "Fasal ka munafa, kharch aur pani ki zaroorat aasani se compare karein.",
    tab3Heading: "3. Fasal Dekhbhal aur Aaj ka Mausam",
    tab3Subheading: "Buvai, khad, sinchai aur dawa chhidkav ki aasan salah.",
    tab4Heading: "4. Patti Doctor (Rog & Keet Janch)",
    tab4Subheading: "Kharab patti ki photo dalein aur turant ilaj ke upay paayein.",
    leafUploadTitle: "Patti ki Photo Dalein",
    leafDropText: "Photo chunne ke liye yahan tap karein",
    leafDropHint: "Sirf JPEG ya PNG patti photo upload karein.",
    sampleLeafTitle: "Ya Sample Patti Photo Test Karein",
    diseaseEmptyTitle: "Patti Janch ke Liye Taiyar",
    diseaseEmptyDesc: "Left side me photo upload karein ya kisi sample photo par click karein.",
    tab5Heading: "5. Anumanit Upaj aur Munafa",
    tab5Subheading: "Aapke khet se kul quintal upaj aur shuddh munafa.",
    tab6Heading: "6. Aaj ka MP Mandi Bhav",
    tab6Subheading: "Daily mandi rates (₹/Quintal), mandi comparison aur 7-day trend.",
    mpBhavBannerTitle: "🏛️ Madhya Pradesh Taaza Mandi Bhav (Daily Rates)",
    mpBhavBannerSub: "Min, Max aur Modal bhav dekhne ke liye niche mandi chunein",
    selectMandiLabel: "MP Mandi Chunein",
    tabs: [
      { id: 1, short: "Khet & Mitti", full: "1. Khet & Mitti" },
      { id: 2, short: "Fasal Chunein", full: "2. Best Fasalein" },
      { id: 3, short: "Dekhbhal", full: "3. Fasal Salah" },
      { id: 4, short: "Patti Doctor", full: "4. Patti Doctor" },
      { id: 5, short: "Munafa", full: "5. Upaj & Munafa" },
      { id: 6, short: "Mandi Bhav", full: "6. Mandi Bhav" },
    ],
  },
};

/* ==========================================================================
   3. REALISTIC MADHYA PRADESH AGRONOMIC KNOWLEDGE & MOCK DATA ENGINES
   ========================================================================== */
const DISTRICT_BASELINES = {
  Indore: {
    "Black Cotton Soil": { N: 215, P: 24, K: 335, pH: 7.3 },
    Loamy: { N: 230, P: 28, K: 280, pH: 7.0 },
    "Red-Yellow": { N: 185, P: 20, K: 240, pH: 6.7 },
    mandi: "Devi Ahilya Bai Holkar Krishi Upaj Mandi, Indore",
    weatherAlert: {
      Kharif: "Moderate monsoon humidity (76%) in Malwa belt — watch for Soybean Semi-looper & Girdle Beetle over the next 7 days.",
      Rabi: "Clear cool mornings (11°C–24°C) ideal for Sharbati Wheat tillering; monitor aphids in late February.",
    },
  },
  Guna: {
    "Black Cotton Soil": { N: 195, P: 21, K: 300, pH: 7.4 },
    Loamy: { N: 210, P: 24, K: 260, pH: 7.1 },
    "Red-Yellow": { N: 170, P: 18, K: 225, pH: 6.6 },
    mandi: "Guna Krishi Upaj Mandi Samiti",
    weatherAlert: {
      Kharif: "Intermittent dry spell forecast in Guna — ensure protective weeding and conserve soil moisture.",
      Rabi: "Low night temperatures expected; ideal for Chickpea & Mustard, guard against pod borer at flowering.",
    },
  },
  Bhopal: {
    "Black Cotton Soil": { N: 210, P: 25, K: 315, pH: 7.2 },
    Loamy: { N: 225, P: 27, K: 275, pH: 6.9 },
    "Red-Yellow": { N: 180, P: 21, K: 235, pH: 6.7 },
    mandi: "Karond Krishi Upaj Mandi, Bhopal",
    weatherAlert: {
      Kharif: "High rainfall probability in Bhopal region — keep field drainage channels clear to prevent root rot.",
      Rabi: "Morning dew persistence — watch for early rust symptoms in wheat and powdery mildew in chickpea.",
    },
  },
  Ujjain: {
    "Black Cotton Soil": { N: 205, P: 23, K: 345, pH: 7.5 },
    Loamy: { N: 220, P: 26, K: 290, pH: 7.2 },
    "Red-Yellow": { N: 175, P: 19, K: 245, pH: 6.8 },
    mandi: "Chimanganj Krishi Upaj Mandi, Ujjain",
    weatherAlert: {
      Kharif: "Warm humid canopy in Ujjain — yellow mosaic virus vector (whitefly) activity moderate; install yellow sticky traps.",
      Rabi: "Favorable mild winter in Malwa — maintain timely CRI stage irrigation at 21 days after sowing.",
    },
  },
  Sehore: {
    "Black Cotton Soil": { N: 220, P: 26, K: 330, pH: 7.1 },
    Loamy: { N: 235, P: 29, K: 295, pH: 6.9 },
    "Red-Yellow": { N: 190, P: 22, K: 250, pH: 6.6 },
    mandi: "Sehore Krishi Upaj Mandi (Sharbati Hub)",
    weatherAlert: {
      Kharif: "Cloudy skies & warm nights — inspect underside of soybean leaves for Spodoptera egg masses.",
      Rabi: "Prime Sharbati Wheat weather window — avoid excess nitrogen top dressing to prevent lodging.",
    },
  },
};

const PREV_CROP_ADJUSTMENT = {
  Soybean: { N: 18, P: -2, K: 0 },
  Chickpea: { N: 20, P: -1, K: 5 },
  "Pigeon Pea": { N: 24, P: -2, K: 4 },
  "Mung Bean": { N: 16, P: -1, K: 4 },
  "Mung / Urad": { N: 16, P: -1, K: 4 },
  "Black Gram": { N: 17, P: -1, K: 4 },
  Lentil: { N: 18, P: -1, K: 3 },
  "Green Peas": { N: 19, P: -2, K: 4 },
  Groundnut: { N: 15, P: -3, K: -2 },
  "Moth Beans": { N: 14, P: 0, K: 3 },
  "Kidney Beans": { N: 10, P: -3, K: -4 },
  Wheat: { N: -18, P: -4, K: -10 },
  "Paddy / Rice": { N: -20, P: -5, K: -14 },
  Maize: { N: -24, P: -5, K: -12 },
  "Sorghum / Jowar": { N: -18, P: -3, K: -8 },
  "Pearl Millet / Bajra": { N: -14, P: -2, K: -6 },
  "Barley / Jau": { N: -15, P: -3, K: -8 },
  "Kodo / Kutki Millet": { N: -10, P: -1, K: -4 },
  Mustard: { N: -12, P: -3, K: -6 },
  Cotton: { N: -22, P: -6, K: -15 },
  Sugarcane: { N: -30, P: -8, K: -20 },
  "Sesame / Til": { N: -10, P: -2, K: -5 },
  "Linseed / Alsi": { N: -11, P: -2, K: -5 },
  Sunflower: { N: -16, P: -4, K: -10 },
  Garlic: { N: -15, P: -3, K: -10 },
  Onion: { N: -16, P: -4, K: -12 },
  Potato: { N: -22, P: -5, K: -18 },
  Tomato: { N: -18, P: -4, K: -14 },
  Coriander: { N: -8, P: -2, K: -4 },
  Chilli: { N: -14, P: -3, K: -10 },
  "Watermelon / Muskmelon": { N: -10, P: -2, K: -8 },
  "Green Manure": { N: 28, P: 4, K: 12 },
  Fallow: { N: 10, P: 2, K: 8 },
};

const ZONE_SOIL_BASELINES = {
  "Malwa Plateau": {
    "Black Cotton Soil": { N: 212, P: 24, K: 335, pH: 7.4 },
    Loamy: { N: 225, P: 27, K: 285, pH: 7.1 },
    "Red-Yellow": { N: 180, P: 20, K: 240, pH: 6.7 },
    "Alluvial Loam": { N: 240, P: 32, K: 295, pH: 7.1 },
    "Sandy Loam": { N: 190, P: 25, K: 240, pH: 7.2 },
  },
  "Vindhya Plateau": {
    "Black Cotton Soil": { N: 215, P: 25, K: 320, pH: 7.2 },
    Loamy: { N: 230, P: 28, K: 280, pH: 6.9 },
    "Red-Yellow": { N: 185, P: 21, K: 240, pH: 6.6 },
    "Alluvial Loam": { N: 245, P: 33, K: 290, pH: 6.9 },
    "Sandy Loam": { N: 195, P: 26, K: 235, pH: 7.0 },
  },
  "Gird / Chambal": {
    "Black Cotton Soil": { N: 195, P: 21, K: 295, pH: 7.5 },
    Loamy: { N: 215, P: 25, K: 265, pH: 7.2 },
    "Red-Yellow": { N: 175, P: 19, K: 230, pH: 6.8 },
    "Alluvial Loam": { N: 230, P: 30, K: 275, pH: 7.2 },
    "Sandy Loam": { N: 180, P: 23, K: 220, pH: 7.3 },
  },
  "Nimar & Narmada Valley": {
    "Black Cotton Soil": { N: 208, P: 23, K: 340, pH: 7.4 },
    Loamy: { N: 222, P: 26, K: 285, pH: 7.1 },
    "Red-Yellow": { N: 182, P: 20, K: 240, pH: 6.8 },
    "Alluvial Loam": { N: 237, P: 31, K: 295, pH: 7.1 },
    "Sandy Loam": { N: 187, P: 24, K: 240, pH: 7.2 },
  },
  "Mahakoshal / Kymore": {
    "Black Cotton Soil": { N: 205, P: 24, K: 305, pH: 7.0 },
    Loamy: { N: 220, P: 26, K: 270, pH: 6.8 },
    "Red-Yellow": { N: 192, P: 22, K: 245, pH: 6.4 },
    "Alluvial Loam": { N: 235, P: 31, K: 280, pH: 6.8 },
    "Sandy Loam": { N: 185, P: 24, K: 225, pH: 6.9 },
  },
  Bundelkhand: {
    "Black Cotton Soil": { N: 190, P: 20, K: 285, pH: 7.2 },
    Loamy: { N: 205, P: 23, K: 255, pH: 6.9 },
    "Red-Yellow": { N: 172, P: 18, K: 225, pH: 6.5 },
    "Alluvial Loam": { N: 220, P: 28, K: 265, pH: 6.9 },
    "Sandy Loam": { N: 170, P: 21, K: 210, pH: 7.0 },
  },
  Baghelkhand: {
    "Black Cotton Soil": { N: 200, P: 22, K: 290, pH: 6.9 },
    Loamy: { N: 215, P: 25, K: 265, pH: 6.7 },
    "Red-Yellow": { N: 188, P: 21, K: 240, pH: 6.3 },
    "Alluvial Loam": { N: 230, P: 30, K: 275, pH: 6.7 },
    "Sandy Loam": { N: 180, P: 23, K: 220, pH: 6.8 },
  },
};

const SOIL_PRESETS = {
  malwa: { N: 210, P: 24, K: 330, pH: 7.4, label: "Malwa Black Cotton" },
  paddy: { N: 165, P: 38, K: 210, pH: 6.3, irrigation: "Canal", label: "Paddy / Wet Alluvial" },
  dryland: { N: 125, P: 28, K: 175, pH: 6.9, irrigation: "Rainfed", label: "Low-N Dryland Pulse" },
  chambal: { N: 175, P: 32, K: 245, pH: 7.3, label: "Chambal Oilseed Loam" },
  horti: { N: 245, P: 48, K: 360, pH: 6.7, irrigation: "Drip", label: "Drip Cash & Fruit" },
};

const CROP_CATALOG = {
  soybean: {
    id: "soybean",
    name: "Soybean (JS-9560 / RVS-2001-4)",
    shortName: "Soybean",
    hindiName: "सोयाबीन",
    season: "Kharif",
    idealPh: [6.0, 7.6],
    waterNeed: "Medium",
    costPerHa: 28500,
    baseYieldQtlPerHa: 19.5,
    basePricePerQtl: 4820,
    harvestWindow: "Late September – Mid October",
    reasons: [
      "Well-suited to MP deep/medium Black Cotton soils (Vertisols) with good drainage.",
      "High regional demand from Indore & Ujjain oil-extraction mills.",
      "Fixes atmospheric nitrogen, enriching soil for the upcoming Rabi Wheat/Chana cycle.",
    ],
  },
  maize: {
    id: "maize",
    name: "Maize (Hybrid DHM-117 / Ganga-11)",
    shortName: "Maize",
    hindiName: "मक्का",
    season: "Kharif",
    idealPh: [5.8, 7.5],
    waterNeed: "Medium-High",
    costPerHa: 31000,
    baseYieldQtlPerHa: 42.0,
    basePricePerQtl: 2240,
    harvestWindow: "Early October – Late October",
    reasons: [
      "Strong response to available Nitrogen and Phosphorus in your soil profile.",
      "High biomass & poultry/starch feed demand across central MP mandis.",
      "Tolerates mild mid-season dry spells better when paired with ridge-furrow sowing.",
    ],
  },
  pigeonpea: {
    id: "pigeonpea",
    name: "Pigeon Pea / Arhar (TJT-501)",
    shortName: "Pigeon Pea (Arhar)",
    hindiName: "अरहर (तुअर)",
    season: "Kharif",
    idealPh: [6.0, 7.8],
    waterNeed: "Low",
    costPerHa: 24000,
    baseYieldQtlPerHa: 14.5,
    basePricePerQtl: 7350,
    harvestWindow: "December – Early January",
    reasons: [
      "Low water requirement — ideal risk hedge for Rainfed or limited-irrigation plots.",
      "Strong MSP & open-market dal mill procurement in Sehore & Bhopal.",
      "Deep taproot breaks hardpan and thrives across varied NPK levels.",
    ],
  },
  wheat: {
    id: "wheat",
    name: "Wheat (Sharbati / HI-1544 Lokwan)",
    shortName: "Wheat",
    hindiName: "गेहूँ (शरबती/लोकवन)",
    season: "Rabi",
    idealPh: [6.3, 7.8],
    waterNeed: "High",
    costPerHa: 34000,
    baseYieldQtlPerHa: 44.0,
    basePricePerQtl: 2680,
    harvestWindow: "Mid March – Early April",
    reasons: [
      "MP Sharbati & Lokwan varieties command premium mandi rates in Sehore & Indore.",
      "Your Potassium and neutral-to-slightly-alkaline pH support strong grain filling.",
      "High yield stability when tubewell/canal irrigation is available.",
    ],
  },
  chickpea: {
    id: "chickpea",
    name: "Chickpea / Chana (JG-14 / RVG-202)",
    shortName: "Chickpea (Chana)",
    hindiName: "चना",
    season: "Rabi",
    idealPh: [6.0, 7.8],
    waterNeed: "Low",
    costPerHa: 23500,
    baseYieldQtlPerHa: 18.0,
    basePricePerQtl: 5650,
    harvestWindow: "Late February – Mid March",
    reasons: [
      "Thrives on residual soil moisture with only 1–2 supplemental irrigations.",
      "Lower cultivation cost and strong net margin per hectare in Guna & Malwa.",
      "High protein pulse demand across APMC mandis and verified bulk buyers.",
    ],
  },
  mustard: {
    id: "mustard",
    name: "Mustard (Pusa Vijay / RH-749)",
    shortName: "Mustard",
    hindiName: "सरसों",
    season: "Rabi",
    idealPh: [6.0, 7.7],
    waterNeed: "Low-Medium",
    costPerHa: 21500,
    baseYieldQtlPerHa: 17.5,
    basePricePerQtl: 5820,
    harvestWindow: "Mid February – Early March",
    reasons: [
      "Fast-maturing Rabi oilseed crop with low input & water requirements.",
      "Well suited to northern/central MP winters (Guna, Bhopal) with minimal frost injury.",
      "High oil percentage fetches strong buyer bids above MSP.",
    ],
  },
};

function computeMockCropRecommendations(soil) {
  const seasonCrops = Object.values(CROP_CATALOG).filter((c) => c.season === soil.season);
  const scored = seasonCrops.map((crop) => {
    let score = 82;

    // pH suitability bonus
    if (soil.pH >= crop.idealPh[0] && soil.pH <= crop.idealPh[1]) {
      score += 8;
    } else {
      score -= Math.min(18, Math.abs(soil.pH - 6.8) * 6);
    }

    // Irrigation alignment
    if (soil.irrigation === "Rainfed" && crop.waterNeed === "Low") score += 7;
    if (soil.irrigation === "Rainfed" && crop.waterNeed === "High") score -= 14;
    if ((soil.irrigation === "Tubewell" || soil.irrigation === "Drip") && crop.waterNeed !== "Low") score += 5;

    // Nutrient alignment
    if (crop.id === "maize" && soil.N >= 210) score += 5;
    if (crop.id === "soybean" && soil.P >= 22) score += 5;
    if (crop.id === "wheat" && soil.N >= 200 && soil.K >= 280) score += 6;
    if (crop.id === "chickpea" && soil.N < 210) score += 4;
    if (soil.district === "Indore" && crop.id === "soybean") score += 3;
    if (soil.district === "Sehore" && crop.id === "wheat") score += 4;
    if (soil.district === "Guna" && (crop.id === "chickpea" || crop.id === "mustard")) score += 3;

    const confidence = Math.max(64, Math.min(97, Math.round(score)));
    const yieldAdj = crop.baseYieldQtlPerHa * (0.92 + (confidence - 70) * 0.004);
    const revenue = Math.round(yieldAdj * crop.basePricePerQtl);
    const netProfit = revenue - crop.costPerHa;

    return {
      ...crop,
      confidence,
      estimatedCostPerHa: crop.costPerHa,
      estimatedNetProfitPerHa: netProfit,
      estimatedRevenuePerHa: revenue,
    };
  });

  scored.sort((a, b) => b.confidence - a.confidence);
  return {
    season: soil.season,
    district: soil.district,
    recommendations: scored.slice(0, 3),
  };
}

function computeMockAdvisoryAndYield({ cropId, soilProfile }) {
  const crop = CROP_CATALOG[cropId] || CROP_CATALOG.soybean;
  const baseline = DISTRICT_BASELINES[soilProfile.district] || DISTRICT_BASELINES.Indore;

  // Dynamic NPK prescription note based on farmer's soil N/P/K
  const nStatus = soilProfile.N < 200 ? "Low (apply +15% basal Urea)" : soilProfile.N > 280 ? "Sufficient (reduce Urea by 15%)" : "Medium (standard dose)";
  const pStatus = soilProfile.P < 20 ? "Low (ensure full DAP/SSP basal dose)" : "Adequate";
  const kStatus = soilProfile.K < 220 ? "Low (add 25 kg/ha MOP)" : "Rich (MP black soil reserve)";

  const seedRates = {
    soybean: "75–80 kg/ha • Row spacing 45 cm • Treat seeds with Thiram (2g/kg) + Rhizobium & PSB culture.",
    maize: "20 kg/ha • Spacing 60 × 20 cm • Treat with Imidacloprid 600 FS (5 ml/kg) against shoot fly.",
    pigeonpea: "15–18 kg/ha • Spacing 75 × 25 cm • Treat with Trichoderma viride (5g/kg) + Rhizobium.",
    wheat: "100–120 kg/ha (line sowing) • Treat with Carboxin + Thiram (2g/kg) against loose smut.",
    chickpea: "75–85 kg/ha • Spacing 30 × 10 cm • Treat with Trichoderma (4g/kg) + Chickpea Rhizobium.",
    mustard: "4–5 kg/ha • Spacing 45 × 15 cm • Treat with Metalaxyl (6g/kg) against white rust.",
  };

  const irrigationSchedules = {
    soybean: "Rainfed primary; give life-saving irrigation at pod initiation (45–55 DAS) and seed filling (70–80 DAS) if dry spell exceeds 12 days.",
    maize: "Critical stages: Knee-high (25–30 DAS), Tasseling (45–50 DAS), and Cob filling (65–75 DAS). Avoid waterlogging.",
    pigeonpea: "Requires minimal water; 1 protective irrigation at branching and 1 at pod filling boosts yield by 18–22%.",
    wheat: "4–5 irrigations via " + soilProfile.irrigation + ": CRI (21 DAS), Tillering (40 DAS), Jointing (60 DAS), Flowering (80 DAS), Milk stage (100 DAS).",
    chickpea: "2 irrigations: Pre-flowering (40–45 DAS) and Pod development (70–75 DAS). Avoid over-irrigation to prevent wilt.",
    mustard: "2 irrigations: Rosette stage (30–35 DAS) and Siliqua/Pod formation (60–65 DAS).",
  };

  const advisoryStages = [
    {
      id: "sowing",
      title: "Stage 1: Sowing & Seed Treatment",
      timing: "Day 0 – Day 7",
      summary: seedRates[crop.id] || seedRates.soybean,
      checklist: [
        `Use certified MP seed lot for ${crop.shortName}.`,
        "Complete bio-fertilizer + fungicide seed treatment in shade 2 hours before sowing.",
        "Maintain recommended sowing depth (3–5 cm) for uniform germination.",
      ],
    },
    {
      id: "fertilizer",
      title: "Stage 2: NPK Fertilizer Schedule",
      timing: "Basal + 25–35 DAS",
      summary: `Adjusted to your Soil Profile (N: ${soilProfile.N}, P: ${soilProfile.P}, K: ${soilProfile.K} kg/ha): N is ${nStatus}; P is ${pStatus}; K is ${kStatus}.`,
      checklist: [
        "Apply full Phosphorus & Potassium along with 50% Nitrogen as basal dose at sowing.",
        "Top-dress remaining Nitrogen after first weeding / light rainfall or irrigation.",
        "Avoid broadcasting Urea on dry soil; incorporate lightly.",
      ],
    },
    {
      id: "irrigation",
      title: "Stage 3: Irrigation Timings",
      timing: "Critical Growth Stages",
      summary: irrigationSchedules[crop.id] || irrigationSchedules.soybean,
      checklist: [
        `Active irrigation method: ${soilProfile.irrigation}. Check soil moisture at 10 cm depth before watering.`,
        "Ensure field bund drainage channels are open during heavy monsoon spells.",
      ],
    },
    {
      id: "weather_pest",
      title: `Stage 4: ${soilProfile.district} District Weather & Pest Risk Alert`,
      timing: "Live 7-Day Advisory",
      isAlert: true,
      summary: baseline.weatherAlert[soilProfile.season] || baseline.weatherAlert.Kharif,
      checklist: [
        "Install 5 pheromone traps / hectare for early caterpillar monitoring.",
        "Avoid spraying during midday heat or high winds (> 15 km/h).",
      ],
    },
  ];

  // Yield calculation based on plot area, soil score, and irrigation
  const irrigationMult = { Drip: 1.12, Tubewell: 1.07, Canal: 1.04, Rainfed: crop.waterNeed === "High" ? 0.78 : 0.94 }[soilProfile.irrigation] || 1.0;
  const phPenalty = soilProfile.pH >= crop.idealPh[0] && soilProfile.pH <= crop.idealPh[1] ? 1.0 : 0.90;
  const yieldPerHa = +(crop.baseYieldQtlPerHa * irrigationMult * phPenalty).toFixed(1);
  const totalYieldQtl = +(yieldPerHa * soilProfile.plotArea).toFixed(1);
  const qualityGrade = phPenalty === 1.0 && irrigationMult >= 1.0 ? "Grade A" : "Grade B";

  const mandiInfo = computeMockMandiData({ cropId: crop.id, district: soilProfile.district });
  const expectedPricePerQtl = qualityGrade === "Grade A" ? mandiInfo.modalPrice + 80 : mandiInfo.modalPrice - 60;
  const projectedRevenue = Math.round(totalYieldQtl * expectedPricePerQtl);
  const totalCost = Math.round(crop.costPerHa * soilProfile.plotArea);
  const projectedNetProfit = projectedRevenue - totalCost;

  return {
    crop,
    advisoryStages,
    yieldPrediction: {
      yieldPerHa,
      totalYieldQtl,
      qualityGrade,
      harvestWindow: crop.harvestWindow,
      expectedPricePerQtl,
      projectedRevenue,
      totalCost,
      projectedNetProfit,
    },
  };
}

function computeMockMandiData({ cropId, district }) {
  const crop = CROP_CATALOG[cropId] || CROP_CATALOG.soybean;
  const baseline = DISTRICT_BASELINES[district] || DISTRICT_BASELINES.Indore;
  const districtOffset = { Indore: 110, Ujjain: 85, Sehore: 95, Bhopal: 45, Guna: 20 }[district] || 50;
  const modalPrice = crop.basePricePerQtl + districtOffset;
  const minPrice = modalPrice - 340;
  const maxPrice = modalPrice + 290;

  return {
    mandiName: baseline.mandi,
    district,
    cropName: crop.shortName,
    modalPrice,
    minPrice,
    maxPrice,
    freshness: `Updated Today, ${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })} IST`,
    bids: [
      {
        id: "BID-101",
        buyerName: "Malwa Agro Traders Pvt. Ltd.",
        location: `${district} APMC Yard`,
        verified: true,
        bidPrice: modalPrice + 110,
        requestedQty: 35,
        status: "Active",
      },
      {
        id: "BID-102",
        buyerName: "Narmada FPO Procurement Hub",
        location: "Sehore / Bhopal Corridor",
        verified: true,
        bidPrice: modalPrice + 40,
        requestedQty: 60,
        status: "Active",
      },
      {
        id: "BID-103",
        buyerName: "Vindhya Grain & Oil Mills",
        location: "Ujjain Industrial Area",
        verified: true,
        bidPrice: modalPrice - 30,
        requestedQty: 100,
        status: "Active",
      },
    ],
  };
}

/**
 * Khetiwadi-style Madhya Pradesh Multi-Mandi Daily Bhav Directory
 */
const MP_MANDI_DIRECTORY = {
  Indore: {
    key: "Indore",
    name: "Indore Mandi (इंदौर मंडी)",
    yard: "Devi Ahilya Bai Holkar / Choithram APMC",
    offset: 110,
  },
  Neemuch: {
    key: "Neemuch",
    name: "Neemuch Mandi (नीमच मंडी)",
    yard: "Krishi Upaj Mandi Samiti, Neemuch",
    offset: 145,
  },
  Mandsaur: {
    key: "Mandsaur",
    name: "Mandsaur Mandi (मंदसौर मंडी)",
    yard: "Krishi Upaj Mandi Samiti, Mandsaur",
    offset: 125,
  },
  Ujjain: {
    key: "Ujjain",
    name: "Ujjain Mandi (उज्जैन मंडी)",
    yard: "Chimanganj Krishi Upaj Mandi",
    offset: 85,
  },
  Sehore: {
    key: "Sehore",
    name: "Sehore Mandi (सीहोर मंडी)",
    yard: "Sehore Sharbati Grain Mandi",
    offset: 95,
  },
  Bhopal: {
    key: "Bhopal",
    name: "Bhopal Mandi (भोपाल मंडी)",
    yard: "Karond Krishi Upaj Mandi",
    offset: 45,
  },
  Guna: {
    key: "Guna",
    name: "Guna Mandi (गुना मंडी)",
    yard: "Guna APMC Mandi Yard",
    offset: 20,
  },
  Pipliya: {
    key: "Pipliya",
    name: "Pipliya Mandi (पिपलिया मंडी)",
    yard: "Pipliya Malwa Garlic & Grain Mandi",
    offset: 135,
  },
};

const MP_BHAV_COMMODITIES = [
  {
    key: "soybean",
    label: "Soybean",
    hindi: "सोयाबीन",
    variety: "पीला सोयाबीन (JS-9560 / FAQ)",
    icon: "🫘",
    baseMin: 4320,
    baseModal: 4820,
    baseMax: 5180,
    arrivalBags: 8400,
    trend: 65,
    history: [4720, 4745, 4730, 4770, 4795, 4810, 4820],
  },
  {
    key: "wheat",
    label: "Wheat",
    hindi: "गेहूँ",
    variety: "शरबती / लोकवन (Sharbati / Lokwan)",
    icon: "🌾",
    baseMin: 2450,
    baseModal: 2790,
    baseMax: 3420,
    arrivalBags: 11200,
    trend: 40,
    history: [2710, 2725, 2740, 2735, 2760, 2775, 2790],
  },
  {
    key: "chickpea",
    label: "Chickpea",
    hindi: "चना",
    variety: "डॉलर काबुली / विशाल देसी चना",
    icon: "🟡",
    baseMin: 5250,
    baseModal: 5720,
    baseMax: 9450,
    arrivalBags: 4650,
    trend: 115,
    history: [5520, 5560, 5590, 5610, 5645, 5680, 5720],
  },
  {
    key: "mustard",
    label: "Mustard",
    hindi: "सरसों / रायड़ा",
    variety: "काली सरसों (42% Oil Content)",
    icon: "🌼",
    baseMin: 5380,
    baseModal: 5820,
    baseMax: 6140,
    arrivalBags: 3900,
    trend: -35,
    history: [5890, 5880, 5865, 5850, 5845, 5835, 5820],
  },
  {
    key: "maize",
    label: "Maize",
    hindi: "मक्का",
    variety: "पीली मक्का (Hybrid Yellow)",
    icon: "🌽",
    baseMin: 1980,
    baseModal: 2240,
    baseMax: 2430,
    arrivalBags: 5100,
    trend: 25,
    history: [2190, 2200, 2195, 2210, 2220, 2230, 2240],
  },
  {
    key: "pigeonpea",
    label: "Pigeon Pea",
    hindi: "अरहर (तुअर)",
    variety: "लाल तुअर (TJT-501 FAQ)",
    icon: "🟤",
    baseMin: 6850,
    baseModal: 7350,
    baseMax: 7820,
    arrivalBags: 1950,
    trend: 90,
    history: [7180, 7210, 7240, 7270, 7295, 7320, 7350],
  },
  {
    key: "garlic",
    label: "Garlic",
    hindi: "लहसुन",
    variety: "ऊटी / देसी लहसुन (Box Quality)",
    icon: "🧄",
    baseMin: 6400,
    baseModal: 11200,
    baseMax: 16800,
    arrivalBags: 9800,
    trend: 320,
    history: [10450, 10600, 10720, 10850, 10940, 11060, 11200],
  },
  {
    key: "onion",
    label: "Onion",
    hindi: "प्याज़",
    variety: "लाल प्याज़ (Malwa Super)",
    icon: "🧅",
    baseMin: 1150,
    baseModal: 1960,
    baseMax: 2540,
    arrivalBags: 14600,
    trend: -45,
    history: [2040, 2030, 2015, 2000, 1985, 1975, 1960],
  },
  {
    key: "cotton",
    label: "Cotton",
    hindi: "कपास",
    variety: "देसी / बीटी कपास (Long Staple)",
    icon: "☁️",
    baseMin: 6900,
    baseModal: 7450,
    baseMax: 7980,
    arrivalBags: 6200,
    trend: 85,
    history: [7210, 7260, 7300, 7340, 7380, 7415, 7450],
  },
  {
    key: "rice",
    label: "Rice (Paddy)",
    hindi: "धान",
    variety: "बासमती PB-1 / क्रांति FAQ",
    icon: "🍚",
    baseMin: 2750,
    baseModal: 3180,
    baseMax: 3890,
    arrivalBags: 9400,
    trend: 55,
    history: [3030, 3055, 3080, 3105, 3130, 3155, 3180],
  },
  {
    key: "mungbean",
    label: "Mung Bean",
    hindi: "मूंग",
    variety: "विराट ग्रीष्मकालीन मूंग (FAQ)",
    icon: "🫛",
    baseMin: 7800,
    baseModal: 8550,
    baseMax: 9100,
    arrivalBags: 3800,
    trend: 140,
    history: [8210, 8260, 8320, 8380, 8440, 8500, 8550],
  },
  {
    key: "blackgram",
    label: "Black Gram",
    hindi: "उड़द",
    variety: "काली उड़द (PU-31 FAQ)",
    icon: "🫘",
    baseMin: 6950,
    baseModal: 7600,
    baseMax: 8250,
    arrivalBags: 3100,
    trend: 70,
    history: [7390, 7420, 7460, 7495, 7530, 7565, 7600],
  },
  {
    key: "lentil",
    label: "Lentil",
    hindi: "मसूर",
    variety: "मलिका मसूर (JL-3 Bold)",
    icon: "🥣",
    baseMin: 5850,
    baseModal: 6450,
    baseMax: 6920,
    arrivalBags: 2900,
    trend: 50,
    history: [6290, 6320, 6340, 6370, 6400, 6425, 6450],
  },
];

function getMandiRowForCommodity(mandiKey, commodity) {
  const mandi = MP_MANDI_DIRECTORY[mandiKey] || MP_MANDI_DIRECTORY.Indore;
  // Realistic regional specialization boosts (e.g. Neemuch/Pipliya for Garlic, Sehore for Wheat, Indore for Soybean/Dollar Chana)
  let special = 0;
  if (commodity.key === "garlic" && (mandiKey === "Neemuch" || mandiKey === "Pipliya" || mandiKey === "Mandsaur")) special = 420;
  if (commodity.key === "wheat" && mandiKey === "Sehore") special = 280;
  if (commodity.key === "soybean" && (mandiKey === "Indore" || mandiKey === "Ujjain")) special = 75;
  if (commodity.key === "chickpea" && mandiKey === "Indore") special = 180;
  if (commodity.key === "mustard" && mandiKey === "Guna") special = 140;

  const delta = mandi.offset + special;
  return {
    ...commodity,
    min: commodity.baseMin + Math.round(delta * 0.7),
    modal: commodity.baseModal + delta,
    max: commodity.baseMax + Math.round(delta * 1.15),
    arrivalBags: Math.round(commodity.arrivalBags * (0.72 + ((mandi.offset % 90) / 150))),
    history: commodity.history.map((v) => v + delta),
  };
}

const SAMPLE_LEAF_SCENARIOS = {
  healthy: {
    id: "healthy",
    title: "Healthy Soybean Leaf",
    subtitle: "Crisp green lamina, no lesions",
    confidence: 0.94,
    detectedClass: "Healthy Leaf (No Disease / Pest Detected)",
    severity: "None",
    organicAdvisory: [
      "No pesticide spray needed — continue regular weekly field scouting.",
      "Maintain balanced soil moisture and apply foliar Neem Seed Kernel Extract (NSKE 5%) only preventively every 20 days.",
    ],
    chemicalAdvisory: [
      "Zero chemical application advised. Avoid unnecessary sprays to preserve beneficial ladybird beetles.",
    ],
  },
  caterpillar: {
    id: "caterpillar",
    title: "Caterpillar Damage",
    subtitle: "Irregular defoliation & chewing marks",
    confidence: 0.88,
    detectedClass: "Spodoptera / Leaf-Eating Caterpillar Damage",
    severity: "Moderate–High",
    organicAdvisory: [
      "Install 5 pheromone traps/ha and bird perches (15/ha) across the plot immediately.",
      "Spray Bacillus thuringiensis (Bt) @ 1 kg/ha or Neem Oil (1500 ppm) @ 3 ml/L water during evening hours.",
    ],
    chemicalAdvisory: [
      "If > 10% defoliation persists, spray Emamectin Benzoate 5% SG @ 0.4 g/L or Chlorantraniliprole 18.5% SC @ 0.3 ml/L water.",
      "Observe a 14-day pre-harvest safety interval before picking.",
    ],
  },
  diabrotica: {
    id: "diabrotica",
    title: "Diabrotica speciosa Beetle Damage",
    subtitle: "Circular shot-hole feeding pattern",
    confidence: 0.84,
    detectedClass: "Diabrotica speciosa (Leaf Beetle) Shot-Hole Damage",
    severity: "Moderate",
    organicAdvisory: [
      "Use yellow sticky traps (10/acre) along plot borders to trap adult beetles.",
      "Apply Beauveria bassiana bio-insecticide @ 5 g/L or Azadirachtin 3000 ppm @ 2 ml/L water.",
    ],
    chemicalAdvisory: [
      "If beetle count exceeds 4 per plant, spray Lambda-cyhalothrin 5% EC @ 1 ml/L or Thiamethoxam 25% WG @ 0.25 g/L.",
      "Spray in the early morning when beetles are active on upper foliage.",
    ],
  },
  blurry: {
    id: "blurry",
    title: "Blurry / Low-Light Photo",
    subtitle: "Out-of-focus / dark shadow sample",
    confidence: 0.42,
    detectedClass: "Uncertain",
    severity: "Unknown",
    organicAdvisory: [],
    chemicalAdvisory: [],
  },
};

function computeMockDiseaseDetection(payload) {
  if (payload.sampleKey && SAMPLE_LEAF_SCENARIOS[payload.sampleKey]) {
    const s = SAMPLE_LEAF_SCENARIOS[payload.sampleKey];
    return {
      ...s,
      threshold: CONFIDENCE_THRESHOLD,
      passedGate: s.confidence >= CONFIDENCE_THRESHOLD,
    };
  }

  // Uploaded custom file evaluation (uses computed image heuristic if provided)
  const fileName = (payload.fileName || "").toLowerCase();
  let confidence = payload.heuristicConfidence ?? 0.86;
  let scenario = SAMPLE_LEAF_SCENARIOS.caterpillar;

  if (fileName.includes("blur") || fileName.includes("dark") || fileName.includes("low")) {
    confidence = 0.44;
    scenario = SAMPLE_LEAF_SCENARIOS.blurry;
  } else if (fileName.includes("healthy") || fileName.includes("good")) {
    confidence = 0.93;
    scenario = SAMPLE_LEAF_SCENARIOS.healthy;
  } else if (fileName.includes("beetle") || fileName.includes("diabrotica")) {
    confidence = 0.83;
    scenario = SAMPLE_LEAF_SCENARIOS.diabrotica;
  }

  return {
    ...scenario,
    title: payload.fileName || "Uploaded Leaf Photo",
    confidence,
    threshold: CONFIDENCE_THRESHOLD,
    passedGate: confidence >= CONFIDENCE_THRESHOLD,
  };
}

/* ==========================================================================
   4. CENTRAL APPLICATION STATE
   ========================================================================== */
const state = {
  lang: "en",
  user: null, // { name, identifier, role, district }
  activeTab: 1,
  completedSteps: new Set(),
  authMode: "login", // "login" | "register"
  selectedRole: "farmer", // "farmer" | "admin"

  soilMode: "easy", // "easy" | "ocr" | "manual"
  ocrScannedData: null,
  soilProfile: {
    plotArea: 2.5,
    district: "Indore",
    irrigation: "Tubewell",
    season: "Kharif",
    N: 210,
    P: 24,
    K: 310,
    pH: 7.1,
    soilType: "Black Cotton Soil",
    prevCrop: "Soybean",
    cropGoal: "All",
    includeAllSeasons: true,
    isEstimated: false,
  },
  profileId: null,

  selectedModel: "ensemble",
  globalTop3: [],
  recommendations: [],
  expandedRecommendations: [],
  tab2Category: "All",
  tab2Sort: "confidence",
  tab2ShowAll: false,
  selectedCrop: null, // crop object
  advisoryStages: [],
  completedAdvisoryIds: new Set(),
  yieldPrediction: null,

  mandiData: null,
  bhavMandiKey: "Indore",
  bhavCropFilter: "all",
  bhavSearchQuery: "",
  compareCommodityKey: "soybean",
  listingPublished: false,
  listingDetails: null,
  escrowStep: 0, // 0 = Not started, 1 = Published, 2 = Bid Accepted, 3 = Quality Grading & Pickup, 4 = Escrow Released
  acceptedBid: null,
  counterTargetBidId: null,
  feedbackSubmitted: null,
};

/* ==========================================================================
   5. INITIALIZATION & EVENT BINDING
   ========================================================================== */
document.addEventListener("DOMContentLoaded", () => {
  try {
    const savedLang = localStorage.getItem("krishisahayak_lang");
    if (savedLang && I18N[savedLang]) state.lang = savedLang;
  } catch (_) {}
  populateAllMpDistricts();
  initVoiceEngine();
  initMultiModelControls();
  const refW = document.getElementById("refreshWeatherBtn");
  if (refW) {
    refW.addEventListener("click", () => loadAndRenderLiveWeather(true));
  }
  initAuthListeners();
  initNavbarListeners();
  initTab1SoilListeners();
  initTab4LeafListeners();
  initTab6MarketplaceListeners();
  renderSampleLeafCards();
  updateEasyModeSummary();
  applyLanguage();
  restoreSessionFromStorage();
});

const VALID_UI_MODELS = new Set(["ensemble", "random_forest", "xgboost", "decision_tree"]);
function normalizeModelChoice(m) {
  return VALID_UI_MODELS.has(m) ? m : "ensemble";
}

function saveSessionToStorage() {
  if (!state.user) return;
  const payload = {
    user: {
      farmer_id: state.user.farmer_id || "1",
      name: state.user.name,
      district: state.user.district,
      role: state.user.role,
      identifier: state.user.identifier,
    },
    activeTab: state.activeTab || 1,
    profile_id: state.profileId,
    selected_crop: state.selectedCrop,
    selectedModel: normalizeModelChoice(state.selectedModel),
    globalTop3: state.globalTop3 || [],
    plot_area_ha: state.soilProfile.plotArea,
    soilProfile: state.soilProfile,
    recommendations: state.recommendations,
    expandedRecommendations: state.expandedRecommendations || [],
    completedSteps: Array.from(state.completedSteps),
    completedAdvisoryIds: Array.from(state.completedAdvisoryIds),
  };
  try {
    localStorage.setItem(SESSION_STORAGE_KEY, JSON.stringify(payload));
  } catch (_) {
    // ignore storage quota errors
  }
}

function clearSessionStorage() {
  try {
    localStorage.removeItem(SESSION_STORAGE_KEY);
  } catch (_) {
    // ignore
  }
}

function resetUserSessionState() {
  state.profileId = null;
  state.recommendations = [];
  state.expandedRecommendations = [];
  state.globalTop3 = [];
  state.selectedCrop = null;
  state.tab2Category = "All";
  state.tab2Sort = "confidence";
  state.advisoryStages = [];
  state.completedAdvisoryIds = new Set();
  state.yieldPrediction = null;
  state.ocrScannedData = null;
  state.completedSteps = new Set();
  state.activeTab = 1;
  state.soilProfile = {
    plotArea: 2.5,
    district: "Indore",
    irrigation: "Tubewell",
    season: "Kharif",
    N: 210,
    P: 24,
    K: 310,
    pH: 7.1,
    soilType: "Black Cotton Soil",
    prevCrop: "Soybean",
    cropGoal: "All",
    includeAllSeasons: true,
    isEstimated: false,
  };
}

function updateNutrientBadges() {
  const nVal = parseFloat(document.getElementById("inputN")?.value);
  const pVal = parseFloat(document.getElementById("inputP")?.value);
  const kVal = parseFloat(document.getElementById("inputK")?.value);
  const phVal = parseFloat(document.getElementById("inputPh")?.value);

  const setBadge = (elId, text, level) => {
    const el = document.getElementById(elId);
    if (!el) return;
    const cls =
      level === "danger"
        ? "mt-1 text-[11px] font-bold text-rose-600"
        : level === "warn"
          ? "mt-1 text-[11px] font-bold text-[#D97706]"
          : level === "rich"
            ? "mt-1 text-[11px] font-bold text-sky-700"
            : "mt-1 text-[11px] font-semibold text-[#15803D]";
    el.className = cls;
    el.textContent = text;
  };

  if (Number.isNaN(nVal)) setBadge("nStatusBadge", "● Enter Nitrogen value", "warn");
  else if (nVal < 0 || nVal > 1000) setBadge("nStatusBadge", "⚠️ Out of Range (0–1000)", "danger");
  else if (nVal < 180) setBadge("nStatusBadge", `● Low (${nVal} kg/ha) — Legumes fit well`, "warn");
  else if (nVal <= 280) setBadge("nStatusBadge", `● Medium (${nVal} kg/ha)`, "good");
  else setBadge("nStatusBadge", `● High (${nVal} kg/ha) — Rich N`, "rich");

  if (Number.isNaN(pVal)) setBadge("pStatusBadge", "● Enter Phosphorus", "warn");
  else if (pVal < 0 || pVal > 500) setBadge("pStatusBadge", "⚠️ Out of Range (0–500)", "danger");
  else if (pVal < 18) setBadge("pStatusBadge", `● Low (${pVal} kg/ha) — Needs DAP/SSP`, "warn");
  else if (pVal <= 35) setBadge("pStatusBadge", `● Adequate (${pVal} kg/ha)`, "good");
  else setBadge("pStatusBadge", `● High (${pVal} kg/ha) — Cash crops thrive`, "rich");

  if (Number.isNaN(kVal)) setBadge("kStatusBadge", "● Enter Potassium", "warn");
  else if (kVal < 0 || kVal > 1200) setBadge("kStatusBadge", "⚠️ Out of Range (0–1200)", "danger");
  else if (kVal < 180) setBadge("kStatusBadge", `● Low (${kVal} kg/ha) — Needs MOP`, "warn");
  else if (kVal <= 280) setBadge("kStatusBadge", `● Medium (${kVal} kg/ha)`, "good");
  else setBadge("kStatusBadge", `● Rich Reserve (${kVal} kg/ha)`, "rich");

  if (Number.isNaN(phVal)) setBadge("phStatusBadge", "● Enter Soil pH", "warn");
  else if (phVal < 3.0 || phVal > 10.0) setBadge("phStatusBadge", "⚠️ Out of Range (3.0–10.0)", "danger");
  else if (phVal < 6.4) setBadge("phStatusBadge", `● Mild Acidic (${phVal}) — Paddy/Fruits`, "rich");
  else if (phVal <= 7.6) setBadge("phStatusBadge", `● Neutral Optimal (${phVal})`, "good");
  else setBadge("phStatusBadge", `● Alkaline (${phVal}) — Cotton/Mustard`, "warn");
}

function syncPlotAreaControls(rawVal, source = "") {
  const num = parseFloat(rawVal);
  const valid = !Number.isNaN(num) && num > 0 ? num : 2.5;
  state.soilProfile.plotArea = valid;

  const plotEl = document.getElementById("plotAreaInput");
  if (plotEl && source !== "input") {
    plotEl.value = valid;
  }

  const sliderEl = document.getElementById("plotAreaSlider");
  if (sliderEl && source !== "slider") {
    sliderEl.value = Math.min(12, Math.max(0.5, valid));
  }

  const equivEl = document.getElementById("plotAreaLiveEquiv");
  if (equivEl) {
    const bigha = Math.round(valid * 40) / 10;
    const bighaLabel = state.lang === "hi" ? "बीघा" : "Bigha";
    equivEl.textContent = `~${bigha} ${bighaLabel}`;
  }

  document.querySelectorAll(".area-quick-btn").forEach((btn) => {
    const areaVal = parseFloat(btn.dataset.area);
    const active = Math.abs(areaVal - valid) < 0.05;
    btn.className = active
      ? "area-quick-btn px-2.5 py-1 rounded-lg border-2 border-[#15803D] bg-emerald-50 text-xs font-bold text-[#15803D] cursor-pointer transition"
      : "area-quick-btn px-2.5 py-1 rounded-lg border border-slate-200 bg-slate-50 hover:border-[#15803D] text-xs font-semibold text-slate-700 cursor-pointer transition";
  });
}

function syncSoilVisualTiles(soilVal) {
  document.querySelectorAll(".soil-tile-btn").forEach((btn) => {
    const active = btn.dataset.soil === soilVal;
    btn.className = active
      ? "soil-tile-btn p-2.5 rounded-xl border-2 border-[#15803D] bg-emerald-50 text-left flex items-center gap-2 transition cursor-pointer shadow-xs"
      : "soil-tile-btn p-2.5 rounded-xl border border-slate-200 bg-white hover:bg-slate-50 text-left flex items-center gap-2 transition cursor-pointer";
  });
}

let _farmerTalkTimer = null;
let _farmerSpeakDebounceTimer = null;
let _farmerSpeakSeq = 0;
let _farmerIsSpeaking = false;
let _farmerSpeakStartTime = 0;
let _cachedVoices = [];
let _activeFarmerUtterances = [];

function initVoiceEngine() {
  if (!("speechSynthesis" in window)) return;
  const refreshVoices = () => {
    try {
      const v = window.speechSynthesis.getVoices();
      if (Array.isArray(v) && v.length > 0) {
        _cachedVoices = v;
      }
    } catch (_) {}
  };
  refreshVoices();
  if (typeof window.speechSynthesis.addEventListener === "function") {
    window.speechSynthesis.addEventListener("voiceschanged", refreshVoices);
  } else {
    window.speechSynthesis.onvoiceschanged = refreshVoices;
  }
}

function getAvailableVoices() {
  try {
    const live = window.speechSynthesis && window.speechSynthesis.getVoices ? window.speechSynthesis.getVoices() : [];
    if (Array.isArray(live) && live.length > 0) {
      _cachedVoices = live;
    }
  } catch (_) {}
  return _cachedVoices;
}

function pickBestVoice(langOrder, preferredNames) {
  const voices = getAvailableVoices();
  if (!voices.length) return null;

  for (const prefix of langOrder) {
    const matching = voices.filter((v) => v.lang && v.lang.toLowerCase().startsWith(prefix));
    if (!matching.length) continue;
    for (const hint of preferredNames) {
      const hit = matching.find((v) => (v.name || "").toLowerCase().includes(hint));
      if (hit) return hit;
    }
    const localFirst = matching.find((v) => v.localService !== false);
    return localFirst || matching[0];
  }
  return null;
}

function resolveSpeechConfig(langMode, displayText, spokenOverrideText) {
  const hiVoice = pickBestVoice(
    ["hi-in", "hi"],
    ["swara", "madhur", "google", "hemant", "kalpana", "lekha", "natural", "online"]
  );
  const enVoice = pickBestVoice(
    ["en-in", "en-gb", "en-us", "en-au", "en"],
    ["neerja", "prabhat", "ravi", "heera", "google", "aria", "jenny", "sonia", "libby", "ryan", "natural"]
  );

  if (langMode === "hi") {
    return {
      voice: hiVoice,
      lang: (hiVoice && hiVoice.lang) || "hi-IN",
      rate: 0.93,
      isEnglishVoice: false,
      text: spokenOverrideText || displayText,
    };
  }

  if (langMode === "hinglish") {
    // If hi-IN voice is installed, use Devanagari Hinglish spoken script so hi-IN pronounces
    // both Hindi and English loanwords naturally instead of choking on Romanized ASCII text.
    if (hiVoice && spokenOverrideText) {
      return {
        voice: hiVoice,
        lang: hiVoice.lang || "hi-IN",
        rate: 0.95,
        isEnglishVoice: false,
        text: spokenOverrideText,
      };
    }
    return {
      voice: enVoice,
      lang: (enVoice && enVoice.lang) || "en-IN",
      rate: 0.95,
      isEnglishVoice: true,
      text: displayText,
    };
  }

  // English mode: strictly prefer Indian/standard English voice with clean English text
  return {
    voice: enVoice,
    lang: (enVoice && enVoice.lang) || "en-IN",
    rate: 0.96,
    isEnglishVoice: true,
    text: displayText,
  };
}

function sanitizeTextForSpeech(rawText, isEnglishVoice) {
  let txt = String(rawText || "").trim();
  if (!txt) return "";

  if (isEnglishVoice) {
    // Remove parenthetical Devanagari like "(गेरुआ रोग)" or "(सोयाबीन)" and stray Hindi script
    txt = txt.replace(/\s*\([^\x00-\x7F]+\)/g, "");
    txt = txt.replace(/[\u0900-\u097F]+/g, " ");
    txt = txt
      .replace(/₹/g, " rupees ")
      .replace(/%/g, " percent ")
      .replace(/°C/gi, " degrees Celsius ")
      .replace(/\bkg\/ha\b/gi, " kg per hectare")
      .replace(/\/ha\b/gi, " per hectare")
      .replace(/\/qtl\b/gi, " per quintal")
      .replace(/\/L\b/gi, " per litre")
      .replace(/@/g, " at ")
      .replace(/>=/g, " at least ")
      .replace(/<=/g, " up to ")
      .replace(/>/g, " more than ")
      .replace(/</g, " less than ")
      .replace(/\s*&\s*/g, " and ")
      .replace(/\s*\/\s*/g, " or ");
  } else {
    txt = txt
      .replace(/₹/g, " रुपये ")
      .replace(/%/g, " प्रतिशत ")
      .replace(/°C/gi, " डिग्री सेल्सियस ")
      .replace(/\bkg\/ha\b/gi, " किलो प्रति हेक्टेयर")
      .replace(/\/ha\b/gi, " प्रति हेक्टेयर")
      .replace(/\/qtl\b/gi, " प्रति क्विंटल");
  }

  return txt
    .replace(/\(\s+/g, "(")
    .replace(/\s+\)/g, ")")
    .replace(/\.{2,}/g, ".")
    .replace(/\s{2,}/g, " ")
    .trim();
}

function splitSpeechChunks(text, maxLen = 175) {
  if (text.length <= maxLen) return [text];
  const sentences = text.split(/(?<=[।.!?])\s+/).filter(Boolean);
  const chunks = [];
  let buf = "";
  for (const s of sentences) {
    if (!buf) {
      buf = s;
    } else if (buf.length + 1 + s.length <= maxLen) {
      buf += " " + s;
    } else {
      chunks.push(buf);
      buf = s;
    }
  }
  if (buf) chunks.push(buf);
  return chunks.length ? chunks : [text];
}

function spokenCropLabel(crop, useHindiScript) {
  if (!crop) return "";
  if (useHindiScript) {
    return crop.hindiName || crop.shortName || crop.name || "";
  }
  const raw = crop.shortName || crop.name || "";
  return raw.replace(/\s*\([^\x00-\x7F]+\)/g, "").replace(/[\u0900-\u097F]+/g, "").trim();
}

function stopFarmerTalkAnimationOnly() {
  _farmerIsSpeaking = false;
  if (_farmerTalkTimer) {
    clearTimeout(_farmerTalkTimer);
    _farmerTalkTimer = null;
  }
  const widget = document.getElementById("farmerVoiceWidget");
  const bubble = document.getElementById("farmerSpeechBubble");
  const eqStrip = document.getElementById("farmerEqStrip");
  const stopBtn = document.getElementById("stopFarmerVoiceBtn");
  const sub = document.getElementById("farmerMascotSub");
  const mic = document.getElementById("farmerMicBadge");
  if (widget) widget.classList.remove("farmer-speaking", "border-2", "border-[#15803D]", "bg-emerald-50/40");
  if (bubble) bubble.classList.add("hidden");
  if (eqStrip) eqStrip.classList.add("hidden");
  if (stopBtn) stopBtn.classList.add("hidden");
  if (sub) sub.textContent = uiText("farmerTapToListen");
  if (mic) mic.textContent = "🔊";
}

function startFarmerTalkAnimation(text) {
  stopFarmerTalkAnimationOnly();
  _farmerIsSpeaking = true;
  _farmerSpeakStartTime = Date.now();
  const widget = document.getElementById("farmerVoiceWidget");
  const bubble = document.getElementById("farmerSpeechBubble");
  const speechEl = document.getElementById("farmerSpeechText");
  const eqStrip = document.getElementById("farmerEqStrip");
  const stopBtn = document.getElementById("stopFarmerVoiceBtn");
  const sub = document.getElementById("farmerMascotSub");
  const mic = document.getElementById("farmerMicBadge");

  if (widget) widget.classList.add("farmer-speaking", "border-2", "border-[#15803D]", "bg-emerald-50/40");
  if (speechEl) speechEl.textContent = text;
  if (bubble) bubble.classList.remove("hidden");
  if (eqStrip) eqStrip.classList.remove("hidden");
  if (stopBtn) stopBtn.classList.remove("hidden");
  if (sub) sub.textContent = uiText("farmerSpeaking");
  if (mic) mic.textContent = "🎙️";

  const estMs = Math.min(22000, Math.max(4500, (text ? text.length : 40) * 72));
  const checkEnd = () => {
    if (!_farmerIsSpeaking) return;
    if ("speechSynthesis" in window && (window.speechSynthesis.speaking || window.speechSynthesis.pending)) {
      _farmerTalkTimer = setTimeout(checkEnd, 900);
    } else {
      stopFarmerTalkAnimationOnly();
    }
  };
  _farmerTalkTimer = setTimeout(checkEnd, estMs);
}

function stopFarmerVoice() {
  _farmerSpeakSeq++;
  if (_farmerSpeakDebounceTimer) {
    clearTimeout(_farmerSpeakDebounceTimer);
    _farmerSpeakDebounceTimer = null;
  }
  _activeFarmerUtterances = [];
  try {
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
  } catch (_) {
    // ignore
  }
  stopFarmerTalkAnimationOnly();
}
window.stopFarmerVoice = stopFarmerVoice;

function toggleFarmerVoiceGuide() {
  if (_farmerIsSpeaking) {
    stopFarmerVoice();
    return;
  }
  speakCurrentTabGuide();
}
window.toggleFarmerVoiceGuide = toggleFarmerVoiceGuide;

function speakCurrentTabGuide() {
  const portalVisible = !document.getElementById("portalShell").classList.contains("hidden");
  if (!portalVisible) {
    const enMsg = "Namaste! Welcome to KrishiSahayak. Tap the green 1-Tap Demo button or log in with your mobile number to begin.";
    const hiMsg = "नमस्ते किसान भाई! कृषि सहायक में आपका स्वागत है। शुरू करने के लिए हरा डेमो बटन दबाएं या अपना मोबाइल नंबर डालें।";
    const hinglishDisplay = "Namaste Kisan Bhai! KrishiSahayak me swagat hai. Shuru karne ke liye hara Demo button dabayein ya mobile number dalein.";
    const hinglishSpoken = "नमस्ते किसान भाई! कृषि सहायक में आपका स्वागत है। शुरू करने के लिए हरा डेमो बटन दबाएं या अपना मोबाइल नंबर डालें।";
    if (state.lang === "hi") return speakFarmerText(hiMsg, hiMsg);
    if (state.lang === "hinglish") return speakFarmerText(hinglishDisplay, hinglishSpoken);
    return speakFarmerText(enMsg, enMsg);
  }

  const tab = state.activeTab || 1;
  return speakTabGuide(tab);
}
window.speakCurrentTabGuide = speakCurrentTabGuide;

function speakFarmerText(displayText, spokenOverrideText = null) {
  const seq = ++_farmerSpeakSeq;
  if (_farmerSpeakDebounceTimer) {
    clearTimeout(_farmerSpeakDebounceTimer);
    _farmerSpeakDebounceTimer = null;
  }

  startFarmerTalkAnimation(displayText);
  const portalEl = document.getElementById("portalShell");
  if (portalEl && portalEl.classList.contains("hidden")) {
    showToast(`🔊 ${displayText}`, "info");
  }
  if (!("speechSynthesis" in window) || typeof SpeechSynthesisUtterance === "undefined") {
    return;
  }

  const cfg = resolveSpeechConfig(state.lang, displayText, spokenOverrideText);
  const cleaned = sanitizeTextForSpeech(cfg.text, cfg.isEnglishVoice);
  if (!cleaned) return;
  const chunks = splitSpeechChunks(cleaned);

  try {
    if (window.speechSynthesis.speaking || window.speechSynthesis.pending) {
      window.speechSynthesis.cancel();
    }
  } catch (_) {}

  // Small 65ms delay prevents Chromium/Windows SAPI bug where cancel() kills the next speak()
  _farmerSpeakDebounceTimer = setTimeout(() => {
    if (seq !== _farmerSpeakSeq) return;
    try {
      if (window.speechSynthesis.paused) {
        window.speechSynthesis.resume();
      }
      _activeFarmerUtterances = [];
      chunks.forEach((chunk, idx) => {
        const utter = new SpeechSynthesisUtterance(chunk);
        utter.lang = cfg.lang;
        utter.rate = cfg.rate;
        utter.pitch = 1.0;
        if (cfg.voice) utter.voice = cfg.voice;

        if (idx === chunks.length - 1) {
          utter.onend = () => {
            if (seq === _farmerSpeakSeq && Date.now() - _farmerSpeakStartTime > 1200) {
              stopFarmerTalkAnimationOnly();
            }
          };
        }
        utter.onerror = () => {
          // Keep visual speech bubble running gracefully if TTS fails silently
        };
        _activeFarmerUtterances.push(utter);
        window.speechSynthesis.speak(utter);
      });
    } catch (_) {
      // Visual farmer speech bubble remains active
    }
  }, 65);
}

function speakTabGuide(tabNum) {
  const district = (state.soilProfile && state.soilProfile.district) || "Indore";
  const area = (state.soilProfile && state.soilProfile.plotArea) || 2.5;
  const cropEn = spokenCropLabel(state.selectedCrop, false);
  const cropHi = spokenCropLabel(state.selectedCrop, true);

  if (tabNum === 1) {
    const enMsg = `Step 1: Enter your farm details. Currently ${district} district and ${area} hectares are selected. Pick your soil type below and tap Find Best Crops.`;
    const hiMsg = `चरण एक: अपने खेत की जानकारी भरें। अभी जिला ${district} और खेत ${area} हेक्टेयर चुना गया है। अपनी मिट्टी चुनें और हरी बटन दबाकर अच्छी फसलें देखें।`;
    const hinglishDisplay = `Step 1: Apne khet ki jankari bharein. Abhi zila ${district} aur khet ${area} hectare set hai. Apni mitti chunein aur hara button dabayein.`;
    const hinglishSpoken = `स्टेप एक: अपने खेत की जानकारी भरें। अभी डिस्ट्रिक्ट ${district} और खेत ${area} हेक्टेयर सेट है। अपनी मिट्टी चुनें और हरा बटन दबाएं।`;
    if (state.lang === "hi") return speakFarmerText(hiMsg, hiMsg);
    if (state.lang === "hinglish") return speakFarmerText(hinglishDisplay, hinglishSpoken);
    return speakFarmerText(enMsg, enMsg);
  }

  if (tabNum === 2) {
    const count = (state.expandedRecommendations || state.recommendations || []).length;
    const enMsg = `Step 2: Here are ${count} recommended crops for your farm in ${district}. Compare expected profit and tap Choose This Crop.`;
    const hiMsg = `चरण दो: ${district} के आपके खेत के लिए ${count} अच्छी फसलें तैयार हैं। हर कार्ड पर मुनाफा देखें और पसंदीदा फसल चुनें।`;
    const hinglishDisplay = `Step 2: ${district} me aapke khet ke liye ${count} best fasalein taiyar hain. Profit dekhein aur apni fasal chunein.`;
    const hinglishSpoken = `स्टेप दो: ${district} में आपके खेत के लिए ${count} बेस्ट फसलें तैयार हैं। प्रॉफिट देखें और अपनी फसल चुनें।`;
    if (state.lang === "hi") return speakFarmerText(hiMsg, hiMsg);
    if (state.lang === "hinglish") return speakFarmerText(hinglishDisplay, hinglishSpoken);
    return speakFarmerText(enMsg, enMsg);
  }

  if (tabNum === 3) {
    const w = state._lastWeather;
    const tempVal = w && w.current ? Math.round(w.current.tempC ?? w.current.temp_c ?? 25) : null;
    const weatherEn = tempVal !== null ? ` Live weather is ${tempVal} degrees Celsius, ${w.current.condition}.` : "";
    const weatherHi = tempVal !== null ? ` अभी तापमान ${tempVal} डिग्री सेल्सियस है।` : "";
    const weatherHinglish = tempVal !== null ? ` Abhi mausam ${tempVal} degree hai.` : "";

    const enMsg = cropEn
      ? `Step 3: Care schedule and weather advisory for ${cropEn}.${weatherEn} Check off each stage as you complete it on your farm.`
      : `Step 3: Please choose a crop in Step 2 first to unlock your stage-wise care schedule.${weatherEn}`;
    const hiMsg = cropHi
      ? `चरण तीन: ${cropHi} फसल के लिए मौसम और खाद की सलाह।${weatherHi} नीचे दिए चरण पूरे होने पर टिक लगाएं।`
      : `चरण तीन: मौसम और खाद सलाह देखने के लिए पहले चरण दो से अपनी फसल चुनें।${weatherHi}`;
    const hinglishDisplay = cropEn
      ? `Step 3: ${cropEn} fasal ki sinchai aur khad salah dekhein.${weatherHinglish} Kaam poora hone par tick lagayein.`
      : `Step 3: Fasal salah dekhne ke liye pehle Step 2 se fasal chunein.${weatherHinglish}`;
    const hinglishSpoken = cropHi
      ? `स्टेप तीन: ${cropHi} फसल की सिंचाई और खाद सलाह देखें।${weatherHi} काम पूरा होने पर टिक लगाएं।`
      : `स्टेप तीन: फसल सलाह देखने के लिए पहले स्टेप दो से अपनी फसल चुनें।${weatherHi}`;

    if (state.lang === "hi") return speakFarmerText(hiMsg, hiMsg);
    if (state.lang === "hinglish") return speakFarmerText(hinglishDisplay, hinglishSpoken);
    return speakFarmerText(enMsg, enMsg);
  }

  if (tabNum === 4) {
    if (window._lastDiseaseResult) {
      return speakDiseaseResult();
    }
    const enMsg = "Step 4: Leaf Doctor. Upload a clear leaf photo or tap any sample leaf card below for instant disease diagnosis and treatment.";
    const hiMsg = "चरण चार: पत्ती डॉक्टर। खराब पत्ती की फोटो डालें या नीचे दिए सैंपल फोटो पर दबाकर तुरंत रोग और देशी उपाय जानें।";
    const hinglishDisplay = "Step 4: Patti Doctor. Kharab patti ki photo upload karein ya sample card par tap karke turant rog aur upay dekhein.";
    const hinglishSpoken = "स्टेप चार: पत्ती डॉक्टर। खराब पत्ती की फोटो अपलोड करें या सैंपल कार्ड पर टैप करके तुरंत रोग और उपाय देखें।";
    if (state.lang === "hi") return speakFarmerText(hiMsg, hiMsg);
    if (state.lang === "hinglish") return speakFarmerText(hinglishDisplay, hinglishSpoken);
    return speakFarmerText(enMsg, enMsg);
  }

  if (tabNum === 5) {
    const yp = state.yieldPrediction;
    const netVal = yp ? Math.round(yp.projectedNetProfit ?? yp.netProfit ?? 0) : 0;
    const yieldEn = yp && yp.totalYieldQtl ? ` Expected harvest is ${yp.totalYieldQtl} quintals with net profit of ${netVal} rupees.` : "";
    const yieldHi = yp && yp.totalYieldQtl ? ` अनुमानित पैदावार ${yp.totalYieldQtl} क्विंटल और शुद्ध मुनाफा ${netVal} रुपये है।` : "";
    const yieldHinglish = yp && yp.totalYieldQtl ? ` Anumanit upaj ${yp.totalYieldQtl} quintal aur net munafa ${netVal} rupaye hai.` : "";

    const enMsg = `Step 5: Harvest and profit forecast for ${cropEn || "your selected crop"}.${yieldEn}`;
    const hiMsg = `चरण पांच: ${cropHi || "आपकी चुनी हुई फसल"} से होने वाली कुल पैदावार, ग्रेड और शुद्ध मुनाफा यहाँ देखें।${yieldHi}`;
    const hinglishDisplay = `Step 5: ${cropEn || "Chuni gayi fasal"} ki kul upaj aur net profit yahan dekhein.${yieldHinglish}`;
    const hinglishSpoken = `स्टेप पांच: ${cropHi || "चुनी गई फसल"} की कुल उपज और नेट प्रॉफिट यहां देखें।${yieldHi}`;

    if (state.lang === "hi") return speakFarmerText(hiMsg, hiMsg);
    if (state.lang === "hinglish") return speakFarmerText(hinglishDisplay, hinglishSpoken);
    return speakFarmerText(enMsg, enMsg);
  }

  const mandi = state.bhavMandiKey || district;
  const enMsg = `Step 6: Live Madhya Pradesh e-Mandi prices. Currently showing ${mandi} mandi rates, cross-mandi comparison, and 7-day trend.`;
  const hiMsg = `चरण छह: आज के मध्य प्रदेश मंडी भाव। अभी ${mandi} मंडी के रेट, दूसरी मंडियों से तुलना और 7 दिन का रुझान देख रहे हैं।`;
  const hinglishDisplay = `Step 6: Aaj ka MP Mandi Bhav. Abhi ${mandi} mandi ke rates, rate comparison aur 7 din ka trend dekh rahe hain.`;
  const hinglishSpoken = `स्टेप छह: आज का एमपी मंडी भाव। अभी ${mandi} मंडी के रेट्स, रेट कम्पैरिजन और सात दिन का ट्रेंड देख रहे हैं।`;
  if (state.lang === "hi") return speakFarmerText(hiMsg, hiMsg);
  if (state.lang === "hinglish") return speakFarmerText(hinglishDisplay, hinglishSpoken);
  return speakFarmerText(enMsg, enMsg);
}
window.speakTabGuide = speakTabGuide;

function speakSection(sectionKey, extraId = null) {
  const sp = state.soilProfile || {};
  const district = sp.district || "Indore";
  const area = sp.plotArea || 2.5;
  const bigha = Math.round(area * 40) / 10;
  const season = sp.season || "Kharif";
  const irrigation = sp.irrigation || "Tubewell";
  const cropEn = spokenCropLabel(state.selectedCrop, false) || "your crop";
  const cropHi = spokenCropLabel(state.selectedCrop, true) || "आपकी फसल";

  const say = (en, hi, hinglishDisplay, hinglishSpoken) => {
    if (state.lang === "hi") return speakFarmerText(hi, hi);
    if (state.lang === "hinglish") return speakFarmerText(hinglishDisplay, hinglishSpoken);
    return speakFarmerText(en, en);
  };

  switch (sectionKey) {
    case "auth_hero":
      return say(
        "KrishiSahayak helps Madhya Pradesh farmers in 3 simple steps: first enter your farm and soil details, second get best crop and leaf care advice, and third check live daily mandi prices.",
        "कृषि सहायक मध्य प्रदेश के किसानों को 3 आसान चरणों में मदद करता है: पहले खेत और मिट्टी की जानकारी भरें, फिर सही फसल और पत्ती देखभाल पाएं, और रोजाना मंडी भाव देखें।",
        "KrishiSahayak MP ke kisanon ko 3 aasan steps me madad karta hai: pehle khet aur mitti ki jankari dalein, fir best fasal aur patti salah paayein, aur rozana mandi bhav dekhein.",
        "कृषि सहायक एमपी के किसानों को तीन आसान स्टेप्स में मदद करता है: पहले खेत और मिट्टी की जानकारी डालें, फिर बेस्ट फसल और पत्ती सलाह पाएं, और रोजाना मंडी भाव देखें।"
      );

    case "auth_form":
      return say(
        "Tap the green 1-Tap Farmer Demo button to enter instantly without typing, or log in using your mobile number and password.",
        "बिना टाइप किए तुरंत अंदर जाने के लिए हरा 1-टैप किसान डेमो बटन दबाएं, या अपना मोबाइल नंबर और पासवर्ड डालकर लॉगिन करें।",
        "Bina typing kiye turant enter karne ke liye hara Demo button dabayein, ya apna mobile number aur password daalkar login karein.",
        "बिना टाइपिंग किए तुरंत एंटर करने के लिए हरा डेमो बटन दबाएं, या अपना मोबाइल नंबर और पासवर्ड डालकर लॉगिन करें।"
      );

    case "tab1_farm":
      return say(
        `Section A, Farm and Season Details. Your farm size is ${area} hectares, about ${bigha} Bigha, in ${district} district with ${irrigation} irrigation for ${season} season.`,
        `भाग ए, खेत और मौसम विवरण। आपका खेत ${area} हेक्टेयर, लगभग ${bigha} बीघा है। जिला ${district}, सिंचाई ${irrigation} और मौसम ${season} चुना गया है।`,
        `Section A, Farm & Season Details. Aapka khet ${area} hectare, lagbhag ${bigha} Bigha hai. Zila ${district}, sinchai ${irrigation} aur season ${season} set hai.`,
        `सेक्शन ए, फार्म एंड सीजन डिटेल्स। आपका खेत ${area} हेक्टेयर, लगभग ${bigha} बीघा है। डिस्ट्रिक्ट ${district}, सिंचाई ${irrigation} और सीजन ${season} सेट है।`
      );

    case "tab1_soil": {
      const mode = sp.soilMode || "easy";
      const modeDescEn = mode === "easy" ? "Easy Mode without a Soil Card" : mode === "ocr" ? "Soil Card Photo Scan" : "Manual Soil NPK Numbers";
      const modeDescHi = mode === "easy" ? "बिना मृदा कार्ड आसान मोड" : mode === "ocr" ? "मृदा कार्ड फोटो स्कैन मोड" : "मैनुअल मिट्टी नंबर मोड";
      return say(
        `Section B, Soil Nutrition Input. Currently using ${modeDescEn}. Nitrogen is ${sp.N || 210}, Phosphorus ${sp.P || 24}, Potassium ${sp.K || 310}, and soil pH is ${sp.pH || 7.1}. Tap the green button below to get AI crop matches.`,
        `भाग बी, मिट्टी पोषण जानकारी। अभी ${modeDescHi} सक्रिय है। नाइट्रोजन ${sp.N || 210}, फास्फोरस ${sp.P || 24}, पोटाश ${sp.K || 310} और मिट्टी का पीएच ${sp.pH || 7.1} है। नीचे हरा बटन दबाकर फसल सुझाव देखें।`,
        `Section B, Soil Input Mode. Abhi ${modeDescEn} chalu hai. Nitrogen ${sp.N || 210}, Phosphorus ${sp.P || 24}, Potassium ${sp.K || 310} aur pH ${sp.pH || 7.1} hai. Neeche hara button dabayein.`,
        `सेक्शन बी, सॉइल इनपुट मोड। अभी ${modeDescHi} चालू है। नाइट्रोजन ${sp.N || 210}, फास्फोरस ${sp.P || 24}, पोटाश ${sp.K || 310} और पीएच ${sp.pH || 7.1} है। नीचे हरा बटन दबाएं।`
      );
    }

    case "tab2_filters": {
      const shownCount = (state.expandedRecommendations || state.recommendations || []).length;
      return say(
        `Filter and Sort bar. Showing ${shownCount} crops. Filter by Grains, Pulses, Cash crops, or Fruits, and sort by match percentage, highest profit, lowest expense, or water need.`,
        `फ़िल्टर और क्रम पट्टी। अभी ${shownCount} फसलें दिख रही हैं। आप अनाज, दलहन, नकदी या फल-सब्जी चुन सकते हैं और मुनाफा, लागत या पानी के हिसाब से क्रम बदल सकते हैं।`,
        `Filter aur Sort bar. Abhi ${shownCount} fasalein dikh rahi hain. Aap category filter chunein aur profit, kharch ya pani ke hisaab se sort karein.`,
        `फिल्टर और सॉर्ट बार। अभी ${shownCount} फसलें दिख रही हैं। आप कैटेगरी फिल्टर चुनें और प्रॉफिट, खर्च या पानी के हिसाब से सॉर्ट करें।`
      );
    }

    case "tab2_ai_models": {
      const selEl = document.getElementById("cropModelSelect");
      const mLabel = selEl && selEl.selectedOptions[0] ? selEl.selectedOptions[0].textContent : "Hybrid Crop AI";
      return say(
        `Technical AI Options. Active model is ${mLabel}, trained on 5,350 Madhya Pradesh and global crop rows. Click Model Accuracy to compare Random Forest, XGBoost, and Decision Tree scores.`,
        `तकनीकी एआई विकल्प। अभी ${mLabel} मॉडल सक्रिय है, जो 5,350 फसलों के डेटा पर प्रशिक्षित है। मॉडल सटीकता देखने के लिए मॉडल एक्यूरेसी बटन दबाएं।`,
        `Technical AI Options. Abhi ${mLabel} active hai, jo 5,350 crop rows par trained hai. Model Accuracy par click karke comparison dekhein.`,
        `टेक्निकल एआई ऑप्शंस। अभी ${mLabel} एक्टिव है, जो 5,350 क्रॉप रोज पर ट्रेंड है। मॉडल एक्यूरेसी पर क्लिक करके कम्पैरिजन देखें।`
      );
    }

    case "tab3_weather": {
      const w = state._lastWeather;
      if (!w || !w.current) {
        return say(
          `Live District Weather Report for ${district}. Tap Refresh Weather to load today's temperature, humidity, wind, and spray advice.`,
          `${district} के लिए लाइव मौसम रिपोर्ट। आज का तापमान, नमी, हवा और छिड़काव सलाह देखने के लिए मौसम ताज़ा करें दबाएं।`,
          `${district} ki Live Weather Report. Aaj ka temperature, nami, hawa aur spray salah dekhne ke liye Refresh Weather dabayein.`,
          `${district} की लाइव वेदर रिपोर्ट। आज का टेम्परेचर, नमी, हवा और स्प्रे सलाह देखने के लिए रिफ्रेश वेदर दबाएं।`
        );
      }
      const spray = w.sprayAdvisory || {};
      return say(
        `Weather in ${w.district}: ${Math.round(w.current.tempC)} degrees Celsius, ${w.current.condition}. Humidity ${w.current.humidity} percent, wind ${w.current.windKmh} km per hour. Spray advisory: ${spray.status || "Check conditions"}. ${spray.reason || ""}`,
        `${w.district} का मौसम: तापमान ${Math.round(w.current.tempC)} डिग्री सेल्सियस, नमी ${w.current.humidity} प्रतिशत और हवा ${w.current.windKmh} किलोमीटर प्रति घंटा है। छिड़काव सलाह: ${spray.status || ""}। ${spray.reason || ""}`,
        `${w.district} ka mausam: Temperature ${Math.round(w.current.tempC)} degree Celsius, ${w.current.condition}. Humidity ${w.current.humidity} percent aur wind ${w.current.windKmh} km per hour. Spray salah: ${spray.status || ""}.`,
        `${w.district} का मौसम: टेम्परेचर ${Math.round(w.current.tempC)} डिग्री सेल्सियस, ह्यूमिडिटी ${w.current.humidity} प्रतिशत और हवा ${w.current.windKmh} किलोमीटर प्रति घंटा। स्प्रे सलाह: ${spray.status || ""}।`
      );
    }

    case "tab3_stage": {
      const st = (state.advisoryStages || []).find((s) => s.id === extraId);
      if (!st) return speakTabGuide(3);
      const firstTip = (st.checklist || [])[0] || "";
      const cleanTitle = sanitizeTextForSpeech(st.title, state.lang === "en");
      const cleanSummary = sanitizeTextForSpeech(st.summary, state.lang === "en");
      const cleanTip = sanitizeTextForSpeech(firstTip, state.lang === "en");
      return say(
        `${cleanTitle}, timing ${st.timing}. ${cleanSummary} ${cleanTip ? `Key tip: ${cleanTip}` : ""}`,
        `${st.title}, समय ${st.timing}। ${st.summary} ${firstTip ? `मुख्य सलाह: ${firstTip}` : ""}`,
        `${cleanTitle}, time ${st.timing}. ${cleanSummary} ${cleanTip ? `Tip: ${cleanTip}` : ""}`,
        `${st.title}, टाइम ${st.timing}। ${st.summary} ${firstTip ? `मुख्य टिप: ${firstTip}` : ""}`
      );
    }

    case "tab4_upload": {
      const leafCropEl = document.getElementById("leafCropSelect");
      const leafCrop = leafCropEl ? leafCropEl.value : "Soybean";
      return say(
        `Upload Leaf Photo for ${leafCrop}. Select your crop above, then tap or drag a clear JPEG or PNG photo of a single leaf. Non-image files are safely blocked.`,
        `${leafCrop} पत्ती की फोटो अपलोड करें। ऊपर अपनी फसल चुनें और एक ही पत्ती की साफ JPEG या PNG फोटो चुनें। गलत फाइलें अपने-आप रोक दी जाएंगी।`,
        `${leafCrop} patti ki photo upload karein. Upar fasal chunein aur single patti ki clear JPEG ya PNG photo dalein.`,
        `${leafCrop} पत्ती की फोटो अपलोड करें। ऊपर फसल चुनें और सिंगल पत्ती की क्लियर जेपीईजी या पीएनजी फोटो डालें।`
      );
    }

    case "tab4_samples":
      return say(
        "Quick Sample Leaf Tests. Tap any of the 4 cards below — Healthy Leaf, Caterpillar Damage, Beetle Damage, or Blurry Photo — to test the AI Leaf Doctor immediately.",
        "तुरंत सैंपल पत्ती जांच। नीचे दिए 4 सैंपल कार्ड — स्वस्थ पत्ती, इल्ली नुकसान, भृंग नुकसान या धुंधली फोटो — में से किसी पर भी दबाकर एआई पत्ती डॉक्टर टेस्ट करें।",
        "Quick Sample Leaf Tests. Neeche diye 4 sample cards — Healthy, Caterpillar, Beetle ya Blurry photo — me se kisi par bhi tap karke turant Leaf Doctor test karein.",
        "क्विक सैम्पल लीफ टेस्ट। नीचे दिए चार सैम्पल कार्ड — हेल्दी, कैटरपिलर, बीटल या ब्लरी फोटो — में से किसी पर भी टैप करके तुरंत लीफ डॉक्टर टेस्ट करें।"
      );

    case "tab4_result_empty":
      return say(
        "Diagnosis Result Panel. Once you upload a leaf photo or tap a sample card, the AI shows the disease, confidence score, and organic plus chemical remedies here.",
        "जांच परिणाम पैनल। पत्ती की फोटो डालने या सैंपल कार्ड चुनने के बाद, यहाँ रोग का नाम, विश्वास प्रतिशत और देशी व रासायनिक उपचार दिखाई देंगे।",
        "Result Panel. Patti ki photo upload karne ya sample card tap karne ke baad, yahan bimari ka naam, confidence aur organic-chemical ilaj dikhega.",
        "रिजल्ट पैनल। पत्ती की फोटो अपलोड करने या सैम्पल कार्ड टैप करने के बाद, यहां बीमारी का नाम, कॉनफिडेंस और ऑर्गेनिक-केमिकल इलाज दिखेगा।"
      );

    case "tab5_yield": {
      const yp = state.yieldPrediction;
      if (!yp) return speakTabGuide(5);
      return say(
        `Predicted Harvest Yield for ${cropEn}: ${yp.totalYieldQtl} quintals total, at ${yp.yieldPerHa} quintals per hectare for ${area} hectares, expected quality ${yp.qualityGrade}.`,
        `${cropHi} की अनुमानित पैदावार: कुल ${yp.totalYieldQtl} क्विंटल, ${yp.yieldPerHa} क्विंटल प्रति हेक्टेयर के हिसाब से, और गुणवत्ता ${yp.qualityGrade}।`,
        `${cropEn} ki Anumanit Upaj: kul ${yp.totalYieldQtl} quintal, ${yp.yieldPerHa} quintal per hectare, aur quality ${yp.qualityGrade}.`,
        `${cropHi} की अनुमानित उपज: कुल ${yp.totalYieldQtl} क्विंटल, ${yp.yieldPerHa} क्विंटल प्रति हेक्टेयर, और क्वालिटी ${yp.qualityGrade}।`
      );
    }

    case "tab5_window": {
      const yp = state.yieldPrediction;
      if (!yp) return speakTabGuide(5);
      return say(
        `Estimated Harvest Window: ${yp.harvestWindow} in ${district} district for ${season} season.`,
        `अनुमानित कटाई समय: ${district} जिले में ${season} मौसम के लिए ${yp.harvestWindow}।`,
        `Anumanit Katai Time: ${district} me ${season} season ke liye ${yp.harvestWindow}.`,
        `अनुमानित कटाई टाइम: ${district} में ${season} सीजन के लिए ${yp.harvestWindow}।`
      );
    }

    case "tab5_profit": {
      const yp = state.yieldPrediction;
      if (!yp) return speakTabGuide(5);
      const net = Math.round(yp.projectedNetProfit || 0);
      const rev = Math.round(yp.projectedRevenue || 0);
      const cost = Math.round(yp.totalCost || 0);
      return say(
        `Projected Net Profit is ${net} rupees, from estimated sale revenue of ${rev} rupees minus total farming cost of ${cost} rupees.`,
        `अनुमानित शुद्ध मुनाफा ${net} रुपये है। कुल बिक्री ${rev} रुपये में से खेती लागत ${cost} रुपये घटाने के बाद।`,
        `Anumanit Net Profit ${net} rupaye hai — kul bikri ${rev} rupaye minus kheti kharch ${cost} rupaye.`,
        `अनुमानित नेट प्रॉफिट ${net} रुपये है — कुल बिक्री ${rev} रुपये माइनस खेती खर्च ${cost} रुपये।`
      );
    }

    case "tab5_mandi_cta":
      return say(
        `Check Live Mandi Rates for ${cropEn}. Tap the green button to compare today's prices across Indore, Ujjain, Bhopal, Sehore, Guna, and nearby Madhya Pradesh mandis.`,
        `${cropHi} के आज के मंडी भाव देखें। इंदौर, उज्जैन, भोपाल, सीहोर और गुना की मंडियों में भाव तुलना देखने के लिए हरा बटन दबाएं।`,
        `${cropEn} ke aaj ke mandi rate dekhein. Indore, Ujjain, Bhopal, Sehore aur Guna mandiyon me bhav compare karne ke liye hara button dabayein.`,
        `${cropHi} के आज के मंडी रेट देखें। इंदौर, उज्जैन, भोपाल, सीहोर और गुना मंडियों में भाव कम्पैरिजन के लिए हरा बटन दबाएं।`
      );

    case "tab6_rates": {
      const activeMandi = MP_MANDI_DIRECTORY[state.bhavMandiKey] || MP_MANDI_DIRECTORY.Indore;
      const comm = resolveCommodityForComparison(state.compareCommodityKey);
      const row = getMandiRowForCommodity(activeMandi.key, comm);
      return say(
        `Daily Mandi Rates for ${activeMandi.name}. For ${comm.label}, today's modal rate is ${row.modal} rupees per quintal, ranging from ${row.min} to ${row.max} rupees. Tap any mandi pill above or search any crop below.`,
        `${activeMandi.name} के ताजा मंडी भाव। ${comm.hindi} का आज का मॉडल भाव ${row.modal} रुपये प्रति क्विंटल है, न्यूनतम ${row.min} से अधिकतम ${row.max} रुपये तक। ऊपर से कोई भी मंडी चुनें या फसल खोजें।`,
        `${activeMandi.name} ke daily mandi rates. ${comm.label} ka aaj ka modal rate ${row.modal} rupaye per quintal hai, min ${row.min} se max ${row.max} rupaye tak.`,
        `${activeMandi.name} के डेली मंडी रेट्स। ${comm.hindi} का आज का मॉडल रेट ${row.modal} रुपये प्रति क्विंटल है, मिनिमम ${row.min} से मैक्सिमम ${row.max} रुपये तक।`
      );
    }

    case "tab6_compare": {
      const comm = resolveCommodityForComparison(state.compareCommodityKey);
      const comps = Object.keys(MP_MANDI_DIRECTORY).map((mKey) => ({
        mandi: MP_MANDI_DIRECTORY[mKey],
        row: getMandiRowForCommodity(mKey, comm),
      })).sort((a, b) => b.row.modal - a.row.modal);
      const best = comps[0];
      const low = comps[comps.length - 1];
      const spread = best.row.modal - low.row.modal;
      return say(
        `Multi-Mandi Comparison for ${comm.label}. Highest modal price today is in ${best.mandi.name} at ${best.row.modal} rupees per quintal, which is ${spread} rupees higher than ${low.mandi.name}.`,
        `${comm.hindi} का मंडी भाव तुलना। आज सबसे ज्यादा भाव ${best.mandi.name} में ${best.row.modal} रुपये प्रति क्विंटल है, जो ${low.mandi.name} से ${spread} रुपये अधिक है।`,
        `${comm.label} ki Mandi Comparison. Aaj sabse zyada bhav ${best.mandi.name} me ${best.row.modal} rupaye per quintal hai, jo ${low.mandi.name} se ${spread} rupaye zyada hai.`,
        `${comm.hindi} का मंडी कम्पैरिजन। आज सबसे ज्यादा भाव ${best.mandi.name} में ${best.row.modal} रुपये प्रति क्विंटल है, जो ${low.mandi.name} से ${spread} रुपये ज्यादा है।`
      );
    }

    case "tab6_trend": {
      const comm = resolveCommodityForComparison(state.compareCommodityKey);
      const activeMandi = MP_MANDI_DIRECTORY[state.bhavMandiKey] || MP_MANDI_DIRECTORY.Indore;
      const row = getMandiRowForCommodity(activeMandi.key, comm);
      const vals = row.history || [];
      const net = vals.length >= 2 ? vals[vals.length - 1] - vals[0] : 0;
      const dirEn = net >= 0 ? `up by ${net} rupees` : `down by ${Math.abs(net)} rupees`;
      const dirHi = net >= 0 ? `${net} रुपये की तेजी` : `${Math.abs(net)} रुपये की मंदी`;
      const dirHinglish = net >= 0 ? `${net} rupaye ki tezi` : `${Math.abs(net)} rupaye ki mandi`;
      return say(
        `7-Day Market Trend for ${comm.label} at ${activeMandi.key} mandi. Today's rate is ${row.modal} rupees per quintal, ${dirEn} over the past 7 days.`,
        `${activeMandi.key} मंडी में ${comm.hindi} का 7 दिन का रुझान। आज का भाव ${row.modal} रुपये प्रति क्विंटल है, और पिछले 7 दिनों में ${dirHi} रही है।`,
        `${activeMandi.key} mandi me ${comm.label} ka 7 din ka trend. Aaj ka rate ${row.modal} rupaye per quintal hai aur 7 din me ${dirHinglish} rahi hai.`,
        `${activeMandi.key} मंडी में ${comm.hindi} का सात दिन का ट्रेंड। आज का रेट ${row.modal} रुपये प्रति क्विंटल है और सात दिन में ${dirHi} रही है।`
      );
    }

    case "admin_overview": {
      const cards = Array.from(document.querySelectorAll("#adminMetricsGrid > div")).map((el) => el.textContent.replace(/\s+/g, " ").trim());
      const summary = cards.length ? cards.join(", ") : "Live SQLite operational telemetry.";
      return say(
        `Admin Overview Dashboard. ${summary}.`,
        `एडमिन डैशबोर्ड सारांश। ${summary}।`,
        `Admin Overview Dashboard. ${summary}.`,
        `एडमिन ओवरव्यू डैशबोर्ड। ${summary}।`
      );
    }

    default:
      return speakCurrentTabGuide();
  }
}
window.speakSection = speakSection;

function speakCropSummary(cropId) {
  const crop =
    (state.expandedRecommendations || []).find((c) => c.id === cropId) ||
    state.recommendations.find((c) => c.id === cropId) ||
    CROP_CATALOG[cropId];
  if (!crop) return;
  const ha = state.soilProfile.plotArea || 1;
  const totalProfit = Math.round((crop.estimatedNetProfitPerHa || 0) * ha);
  const nameEn = spokenCropLabel(crop, false);
  const nameHi = spokenCropLabel(crop, true);

  const enMsg = `${nameEn} is a ${crop.confidence} percent match for your farm. Expected net profit is ${crop.estimatedNetProfitPerHa} rupees per hectare, or about ${totalProfit} rupees total for ${ha} hectares.`;
  const hiMsg = `${nameHi} आपके खेत के लिए ${crop.confidence} प्रतिशत उपयुक्त है। अनुमानित मुनाफा ${crop.estimatedNetProfitPerHa} रुपये प्रति हेक्टेयर, यानी आपके ${ha} हेक्टेयर खेत से लगभग ${totalProfit} रुपये मुनाफा।`;
  const hinglishDisplay = `${nameEn} aapke khet ke liye ${crop.confidence} percent best match hai. Net munafa lagbhag ${crop.estimatedNetProfitPerHa} rupaye per hectare, yaani total ${totalProfit} rupaye mil sakta hai.`;
  const hinglishSpoken = `${nameHi} आपके खेत के लिए ${crop.confidence} प्रतिशत बेस्ट मैच है। नेट मुनाफा लगभग ${crop.estimatedNetProfitPerHa} रुपये प्रति हेक्टेयर, यानी टोटल ${totalProfit} रुपये मिल सकता है।`;

  if (state.lang === "hi") return speakFarmerText(hiMsg, hiMsg);
  if (state.lang === "hinglish") return speakFarmerText(hinglishDisplay, hinglishSpoken);
  return speakFarmerText(enMsg, enMsg);
}
window.speakCropSummary = speakCropSummary;

function speakDiseaseResult() {
  const res = window._lastDiseaseResult;
  if (!res) return;
  if (res.status === "uncertain" || !res.passedGate || res.confidence < CONFIDENCE_THRESHOLD) {
    const enMsg = "Photo is unclear or too dark. Please capture a sharp, well-lit photo of a single leaf.";
    const hiMsg = "फोटो धुंधली या कम रोशनी में है। कृपया एक ही पत्ती की साफ और अच्छी रोशनी वाली फोटो दोबारा लें।";
    const hinglishDisplay = "Photo thodi dhundhli ya dark hai. Please ek single patti ki clear aur achhi light me photo dobara lein.";
    const hinglishSpoken = "फोटो थोड़ी धुंधली या डार्क है। प्लीज एक सिंगल पत्ती की क्लियर और अच्छी लाइट में फोटो दोबारा लें।";
    if (state.lang === "hi") return speakFarmerText(hiMsg, hiMsg);
    if (state.lang === "hinglish") return speakFarmerText(hinglishDisplay, hinglishSpoken);
    return speakFarmerText(enMsg, enMsg);
  }
  const pct = Math.round((res.confidence || 0) * 100);
  const stripTrailingDot = (s) => String(s || "").trim().replace(/[.।]+$/g, "");
  const organic = stripTrailingDot((res.organicAdvisory || [])[0] || "");
  const chem = stripTrailingDot((res.chemicalAdvisory || [])[0] || "");
  const cleanClassEn = sanitizeTextForSpeech(res.detectedClass || "Leaf diagnosis", true);
  const cleanOrganicEn = sanitizeTextForSpeech(organic, true);
  const cleanChemEn = sanitizeTextForSpeech(chem, true);

  const enMsg = `${cleanClassEn}, with ${pct} percent confidence. Organic treatment: ${cleanOrganicEn}.${cleanChemEn ? ` If needed: ${cleanChemEn}.` : ""}`;
  const hiMsg = `पत्ती जांच परिणाम: ${res.detectedClass} (${pct} प्रतिशत विश्वास)। देशी उपाय: ${organic}।${chem ? ` आवश्यकता होने पर रासायनिक उपाय: ${chem}।` : ""}`;
  const hinglishDisplay = `Leaf scan result: ${cleanClassEn}, confidence ${pct} percent. Organic upay: ${cleanOrganicEn}.${cleanChemEn ? ` Zaroorat padne par spray: ${cleanChemEn}.` : ""}`;

  if (state.lang === "hi") return speakFarmerText(hiMsg, hiMsg);
  if (state.lang === "hinglish") {
    // Advisories come in English from the backend, so let en-IN/en voice read the Hinglish diagnosis smoothly
    return speakFarmerText(hinglishDisplay, null);
  }
  return speakFarmerText(enMsg, enMsg);
}
window.speakDiseaseResult = speakDiseaseResult;

function syncTab1InputsFromState() {
  const sp = state.soilProfile;
  const distEl = document.getElementById("districtSelect");
  if (distEl) {
    if (!Array.from(distEl.options).some((o) => o.value === sp.district)) {
      populateAllMpDistricts();
    }
    if (Array.from(distEl.options).some((o) => o.value === sp.district)) {
      distEl.value = sp.district;
    }
  }
  syncPlotAreaControls(sp.plotArea);
  const easySoilEl = document.getElementById("easySoilType");
  if (easySoilEl) syncSoilVisualTiles(easySoilEl.value);
  const irrigEl = document.getElementById("irrigationSelect");
  if (irrigEl && sp.irrigation) irrigEl.value = sp.irrigation;
  const nEl = document.getElementById("inputN");
  if (nEl) nEl.value = sp.N;
  const pEl = document.getElementById("inputP");
  if (pEl) pEl.value = sp.P;
  const kEl = document.getElementById("inputK");
  if (kEl) kEl.value = sp.K;
  const phEl = document.getElementById("inputPh");
  if (phEl) phEl.value = sp.pH;
  const modelEl = document.getElementById("cropModelSelect");
  state.selectedModel = normalizeModelChoice(state.selectedModel);
  if (modelEl) modelEl.value = state.selectedModel;

  const incAllEl = document.getElementById("includeAllSeasonsCheck");
  if (incAllEl) incAllEl.checked = sp.includeAllSeasons !== false;

  document.querySelectorAll(".crop-goal-btn").forEach((b) => {
    const active = b.dataset.goal === (sp.cropGoal || "All");
    b.className = active
      ? "crop-goal-btn px-3 py-1.5 rounded-lg border-2 border-[#15803D] bg-emerald-100 text-[#15803D] text-xs font-bold"
      : "crop-goal-btn px-3 py-1.5 rounded-lg border border-slate-300 bg-white text-slate-700 text-xs font-semibold";
  });

  document.querySelectorAll(".season-btn").forEach((b) => {
    const active = b.dataset.season === sp.season;
    b.className = active
      ? "season-btn btn-touch rounded-xl border-2 border-[#15803D] bg-emerald-50 text-[#15803D] font-bold text-xs sm:text-sm"
      : "season-btn btn-touch rounded-xl border border-slate-200 bg-white text-slate-700 font-semibold text-xs sm:text-sm hover:bg-slate-50";
  });

  updateNutrientBadges();
  updateEasyModeSummary();
}

function applyHydratedProfileToState(hydrated) {
  if (!hydrated) return;
  if (hydrated.profile_id) state.profileId = hydrated.profile_id;
  if (hydrated.validatedSoil) {
    state.soilProfile = { ...state.soilProfile, ...hydrated.validatedSoil };
  }
  if (Array.isArray(hydrated.recommendations) && hydrated.recommendations.length > 0) {
    state.recommendations = hydrated.recommendations;
  }
  if (Array.isArray(hydrated.expandedRecommendations) && hydrated.expandedRecommendations.length > 0) {
    state.expandedRecommendations = hydrated.expandedRecommendations;
  }
  if (Array.isArray(hydrated.globalTop3)) {
    state.globalTop3 = hydrated.globalTop3;
  }
  if (hydrated.selectedModel) {
    state.selectedModel = normalizeModelChoice(hydrated.selectedModel);
  }
  if (hydrated.selectedCrop) {
    state.selectedCrop = hydrated.selectedCrop;
    state.completedSteps.add(2);
  }
  if (Array.isArray(hydrated.advisoryStages)) {
    state.advisoryStages = hydrated.advisoryStages;
  }
  if (hydrated.yieldPrediction) {
    state.yieldPrediction = hydrated.yieldPrediction;
  }
  state.completedSteps.add(1);
}

async function restoreSessionFromStorage() {
  try {
    const raw = localStorage.getItem(SESSION_STORAGE_KEY);
    if (!raw) return;
    const saved = JSON.parse(raw);
    if (!saved || !saved.user) return;

    state.user = saved.user;
    state.profileId = saved.profile_id || null;
    if (saved.selectedModel) state.selectedModel = normalizeModelChoice(saved.selectedModel);
    const restoredTab = Number(saved.activeTab) >= 1 && Number(saved.activeTab) <= 6 ? Number(saved.activeTab) : 1;
    if (Array.isArray(saved.globalTop3)) state.globalTop3 = saved.globalTop3;
    if (saved.soilProfile) {
      state.soilProfile = { ...state.soilProfile, ...saved.soilProfile };
    }
    if (Array.isArray(saved.recommendations) && saved.recommendations.length) {
      state.recommendations = saved.recommendations;
    }
    if (Array.isArray(saved.expandedRecommendations) && saved.expandedRecommendations.length) {
      state.expandedRecommendations = saved.expandedRecommendations;
    }
    if (saved.selected_crop) {
      state.selectedCrop = saved.selected_crop;
    }
    if (Array.isArray(saved.completedSteps)) {
      state.completedSteps = new Set(saved.completedSteps);
    }
    if (Array.isArray(saved.completedAdvisoryIds)) {
      state.completedAdvisoryIds = new Set(saved.completedAdvisoryIds);
    }

    await completeLogin(state.user, { restored: true, restoredTab });
  } catch (_) {
    clearSessionStorage();
  }
}

function initNavbarListeners() {
  document.querySelectorAll("#langSwitcher .lang-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.lang = btn.getAttribute("data-lang") || "en";
      applyLanguage();
    });
  });

  document.getElementById("logoutBtn").addEventListener("click", () => {
    state.user = null;
    resetUserSessionState();
    clearSessionStorage();
    document.getElementById("portalShell").classList.add("hidden");
    document.getElementById("logoutBtn").classList.add("hidden");
    document.getElementById("adminPanelBtn").classList.add("hidden");
    document.getElementById("authScreen").classList.remove("hidden");
    showToast("Logged out successfully.", "info");
  });

  const adminBtn = document.getElementById("adminPanelBtn");
  const adminModal = document.getElementById("adminDashboardModal");
  if (adminBtn && adminModal) {
    adminBtn.addEventListener("click", async () => {
      adminModal.classList.remove("hidden");
      await loadAndRenderAdminOverview();
    });
    document.getElementById("closeAdminModalBtn").addEventListener("click", () => {
      adminModal.classList.add("hidden");
    });
  }

  document.getElementById("apiModeText").textContent = USE_MOCK_API ? "Mock Data Mode" : "FastAPI Live Mode";
}

function uiText(key) {
  return (I18N[state.lang] && I18N[state.lang][key]) || I18N.en[key] || key;
}

function applyLanguage() {
  const dict = I18N[state.lang] || I18N.en;
  document.documentElement.lang = state.lang === "hi" ? "hi" : "en";
  try {
    localStorage.setItem("krishisahayak_lang", state.lang);
  } catch (_) {}

  // Stop any previous-language voice playback cleanly on language switch
  if (_farmerIsSpeaking) {
    stopFarmerVoice();
  }

  const voicePill = document.getElementById("farmerVoiceLangPill");
  if (voicePill && dict.farmerVoiceLangLabel) {
    voicePill.textContent = dict.farmerVoiceLangLabel;
  }

  document.querySelectorAll("#langSwitcher .lang-btn").forEach((btn) => {
    const active = btn.getAttribute("data-lang") === state.lang;
    btn.className = active
      ? "lang-btn px-2.5 py-1.5 rounded-lg text-xs font-bold bg-[#15803D] text-white transition"
      : "lang-btn px-2.5 py-1.5 rounded-lg text-xs font-bold text-slate-700 hover:bg-white transition";
  });

  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (dict[key]) {
      el.textContent = dict[key];
    }
  });

  // Update dynamic auth submit button label
  const submitSpan = document.getElementById("authSubmitText");
  if (submitSpan) {
    submitSpan.textContent = state.authMode === "login" ? dict.loginSubmitBtn : dict.registerSubmitBtn;
  }

  updateEasyModeSummary();
  if (state.user) {
    renderLifecycleNavs();
    renderHeaderProfile();
    renderCropRecommendations();
    renderTab3Advisory();
    renderTab5Yield();
    renderTab6Mandi();
    if (state._lastWeather) renderWeatherObject(state._lastWeather);
  }
}

/* ==========================================================================
   6. SCREEN A: AUTHENTICATION & ROLE-BASED LOGIN
   ========================================================================== */
function initAuthListeners() {
  const tabLogin = document.getElementById("authTabLogin");
  const tabReg = document.getElementById("authTabRegister");
  const extraFields = document.getElementById("registerExtraFields");
  const submitText = document.getElementById("authSubmitText");

  function setAuthMode(mode) {
    state.authMode = mode;
    clearAuthErrors();
    if (mode === "login") {
      tabLogin.className = "btn-touch min-h-[42px] rounded-lg text-sm font-bold bg-white text-[#15803D] shadow-sm";
      tabReg.className = "btn-touch min-h-[42px] rounded-lg text-sm font-semibold text-slate-600 hover:text-slate-900";
      extraFields.classList.add("hidden");
      submitText.textContent = I18N[state.lang].loginSubmitBtn;
    } else {
      tabReg.className = "btn-touch min-h-[42px] rounded-lg text-sm font-bold bg-white text-[#15803D] shadow-sm";
      tabLogin.className = "btn-touch min-h-[42px] rounded-lg text-sm font-semibold text-slate-600 hover:text-slate-900";
      extraFields.classList.remove("hidden");
      submitText.textContent = I18N[state.lang].registerSubmitBtn;
    }
  }

  tabLogin.addEventListener("click", () => setAuthMode("login"));
  tabReg.addEventListener("click", () => setAuthMode("register"));

  document.querySelectorAll(".role-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedRole = btn.dataset.role;
      document.querySelectorAll(".role-btn").forEach((b) => {
        const active = b.dataset.role === state.selectedRole;
        b.className = active
          ? "role-btn btn-touch min-h-[46px] px-2 py-2 rounded-xl border-2 border-[#15803D] bg-emerald-50 text-[#15803D] font-bold text-xs sm:text-sm flex-col sm:flex-row"
          : "role-btn btn-touch min-h-[46px] px-2 py-2 rounded-xl border border-slate-200 bg-white text-slate-700 hover:bg-slate-50 font-semibold text-xs sm:text-sm flex-col sm:flex-row";
      });
    });
  });

  // 1-Click Demo Farmer Login (mobile: 9876543210, password: farmer123)
  document.getElementById("demoLoginBtn").addEventListener("click", async () => {
    try {
      const res = await loginAPI({ mobile: "9876543210", password: "farmer123", role: "farmer" });
      if (res.success) {
        await completeLogin(res.user);
        showToast("Welcome Ramesh Patel (Indore, MP) — Live session started!", "success");
      }
    } catch (err) {
      showToast(err.message || "Demo login failed.", "error");
    }
  });

  // Form Submission with Inline Validation
  document.getElementById("authForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    clearAuthErrors();

    const identifier = document.getElementById("authIdentifier").value.trim();
    const password = document.getElementById("authPassword").value;
    const regName = document.getElementById("regNameInput").value.trim();
    const regDistrict = document.getElementById("regDistrictInput").value;

    let hasError = false;

    if (state.authMode === "register" && regName.length < 2) {
      showFieldError("errRegName", "Please enter your full name (at least 2 characters).");
      hasError = true;
    }

    const isTenDigitPhone = /^[6-9]\d{9}$/.test(identifier);
    const isValidEmail = /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(identifier);
    if (!identifier) {
      showFieldError("errAuthIdentifier", "Mobile number or email address is required.");
      hasError = true;
    } else if (!isTenDigitPhone && !isValidEmail) {
      showFieldError("errAuthIdentifier", "Enter a valid 10-digit Indian mobile number (e.g. 9876543210) or email.");
      hasError = true;
    }

    if (!password) {
      showFieldError("errAuthPassword", "Password is required.");
      hasError = true;
    } else if (password.length < 6) {
      showFieldError("errAuthPassword", "Password must be at least 6 characters.");
      hasError = true;
    }

    if (hasError) return;

    const btn = document.getElementById("authSubmitBtn");
    btn.disabled = true;
    try {
      const res = await loginAPI({
        mode: state.authMode,
        role: state.selectedRole,
        identifier,
        password,
        name: regName,
        district: regDistrict,
      });

      if (!res.success) {
        const globalErr = document.getElementById("authGlobalError");
        globalErr.textContent = res.message || "Authentication failed.";
        globalErr.classList.remove("hidden");
        return;
      }

      await completeLogin(res.user);
      showToast(`Signed in as ${res.user.name} (${res.user.role.toUpperCase()})`, "success");
    } catch (err) {
      const globalErr = document.getElementById("authGlobalError");
      globalErr.textContent = err.message;
      globalErr.classList.remove("hidden");
    } finally {
      btn.disabled = false;
    }
  });
}

function showFieldError(id, msg) {
  const el = document.getElementById(id);
  el.textContent = msg;
  el.classList.remove("hidden");
}

function clearAuthErrors() {
  ["errRegName", "errAuthIdentifier", "errAuthPassword", "authGlobalError"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) {
      el.textContent = "";
      el.classList.add("hidden");
    }
  });
}

async function completeLogin(user, opts = {}) {
  state.user = user;
  if (!opts.restored) {
    resetUserSessionState();
    state.soilProfile.district = user.district || "Indore";
  }

  document.getElementById("authScreen").classList.add("hidden");
  document.getElementById("portalShell").classList.remove("hidden");
  document.getElementById("logoutBtn").classList.remove("hidden");
  document.getElementById("adminPanelBtn").classList.toggle("hidden", user.role !== "admin");

  try {
    let hydratedFromDb = false;

    if (!USE_MOCK_API && opts.restored && state.profileId) {
      try {
        const dbProf = await getProfileByIdAPI(state.profileId, state.selectedModel || "ensemble");
        const ownerMatch =
          !dbProf.user_identifier ||
          dbProf.user_identifier === "anonymous" ||
          dbProf.user_identifier.toLowerCase() === (user.identifier || "").toLowerCase();
        if (ownerMatch) {
          applyHydratedProfileToState(dbProf);
          hydratedFromDb = true;
        } else {
          state.profileId = null;
        }
      } catch (_) {
        // Stale or deleted profile_id in localStorage — clean recovery below
        state.profileId = null;
      }
    }

    if (!USE_MOCK_API && !hydratedFromDb && user.identifier) {
      const latestRes = await getLatestUserProfileAPI(user.identifier, state.selectedModel || "ensemble");
      if (latestRes && latestRes.found && latestRes.profile) {
        applyHydratedProfileToState(latestRes.profile);
        hydratedFromDb = true;
      }
    }

    if (!hydratedFromDb && (!state.recommendations || state.recommendations.length === 0 || !state.profileId)) {
      const recRes = await recommendCropAPI({
        ...state.soilProfile,
        userIdentifier: user.identifier || user.farmer_id || "anonymous",
        input_mode: "no_card",
      });
      state.recommendations = recRes.recommendations || [];
      state.expandedRecommendations = recRes.expandedRecommendations || recRes.recommendations || [];
      state.globalTop3 = recRes.globalTop3 || [];
      state.selectedModel = recRes.selectedModel || state.selectedModel || "ensemble";
      if (recRes.profile_id) {
        state.profileId = recRes.profile_id;
      }
      state.completedSteps.add(1);
    }

    const activeCropId = state.selectedCrop ? state.selectedCrop.id : "soybean";
    state.mandiData = await getMandiPricesAPI({ cropId: activeCropId, district: state.soilProfile.district });
  } catch (err) {
    showToast(`Backend sync notice: ${err.message}`, "error");
  }

  state.bhavMandiKey = MP_MANDI_DIRECTORY[state.soilProfile.district] ? state.soilProfile.district : "Indore";
  setSoilInputMode(state.soilMode || "easy");
  syncTab1InputsFromState();

  renderHeaderProfile();
  renderLifecycleNavs();
  renderCropRecommendations();
  renderTab3Advisory();
  renderTab5Yield();
  renderTab6Mandi();
  loadAndRenderLiveWeather();
  const targetTab = opts.restored && opts.restoredTab ? opts.restoredTab : 1;
  switchTab(targetTab, { skipSync: Boolean(state.profileId && state.advisoryStages && state.advisoryStages.length) });
}

/* ==========================================================================
   7. SHARED DIGITAL CROP PROFILE HEADER & 6-STEP LIFECYCLE NAVIGATION
   ========================================================================== */
function renderHeaderProfile() {
  if (!state.user) return;
  const initials = state.user.name
    .split(" ")
    .map((p) => p[0])
    .join("")
    .slice(0, 2)
    .toUpperCase();

  document.getElementById("headerAvatar").textContent = initials || "KS";
  document.getElementById("headerFarmerName").textContent = state.user.name;

  const roleLabels = { farmer: "Farmer", admin: "Admin" };
  document.getElementById("headerRoleBadge").textContent = roleLabels[state.user.role] || "Farmer";

  document.getElementById("headerDistrict").textContent = state.soilProfile.district;
  document.getElementById("headerPlotArea").textContent = `${state.soilProfile.plotArea} ha`;
  document.getElementById("headerSeason").textContent = state.soilProfile.season;

  const cropEl = document.getElementById("headerSelectedCrop");
  if (state.selectedCrop) {
    cropEl.textContent = state.lang === "hi" ? `${state.selectedCrop.hindiName} (${state.selectedCrop.shortName})` : state.selectedCrop.shortName;
  } else {
    cropEl.textContent = state.lang === "hi" ? "चयनित नहीं" : "Not Selected";
  }

  const completedOrCurrent = Math.max(1, state.completedSteps.size + (state.completedSteps.has(state.activeTab) ? 0 : 0));
  const progressStep = Math.max(state.activeTab, state.completedSteps.size);
  document.getElementById("lifecycleProgressPercent").textContent = `${progressStep} / 6`;
  document.getElementById("lifecycleProgressFill").style.width = `${(progressStep / 6) * 100}%`;
}

function renderLifecycleNavs() {
  const tabs = I18N[state.lang].tabs;
  const desktopNav = document.getElementById("desktopTabNav");
  const mobileNav = document.getElementById("mobileBottomNav");

  desktopNav.innerHTML = tabs
    .map((t) => {
      const isActive = state.activeTab === t.id;
      const isDone = state.completedSteps.has(t.id);
      const baseClass = isActive
        ? "bg-[#15803D] text-white border-[#15803D] shadow-sm font-bold"
        : isDone
          ? "bg-emerald-50 text-[#15803D] border-emerald-200 font-semibold hover:bg-emerald-100"
          : "bg-slate-50 text-slate-600 border-slate-200 font-medium hover:bg-slate-100";

      return `
        <button type="button" onclick="switchTab(${t.id})"
          class="btn-touch min-h-[40px] px-3.5 py-1.5 rounded-xl border text-xs sm:text-sm whitespace-nowrap shrink-0 ${baseClass}">
          ${isDone && !isActive ? '<span class="text-[#10B981]">✓</span>' : ""}
          <span>${t.full}</span>
        </button>
      `;
    })
    .join("");

  const mobileIcons = ["🌱", "🌾", "📋", "🔬", "📊", "🏪"];
  mobileNav.innerHTML = tabs
    .map((t, idx) => {
      const isActive = state.activeTab === t.id;
      return `
        <button type="button" onclick="switchTab(${t.id})"
          class="flex-1 py-1.5 px-1 rounded-lg flex flex-col items-center justify-center gap-0.5 text-[10px] leading-tight ${
            isActive ? "text-[#15803D] font-bold bg-emerald-50" : "text-slate-500 font-medium"
          }">
          <span class="text-base">${mobileIcons[idx]}</span>
          <span class="truncate max-w-full">${t.short}</span>
        </button>
      `;
    })
    .join("");
}

async function switchTab(tabNumber, opts = {}) {
  state.activeTab = tabNumber;
  saveSessionToStorage();
  if (tabNumber === 3) {
    loadAndRenderLiveWeather();
  }
  if (tabNumber === 6) {
    state.completedSteps.add(6);
  }
  for (let i = 1; i <= 6; i++) {
    const panel = document.getElementById(`tabPanel${i}`);
    if (panel) {
      panel.classList.toggle("hidden", i !== tabNumber);
    }
  }
  renderLifecycleNavs();
  renderHeaderProfile();
  window.scrollTo({ top: 0, behavior: "smooth" });

  if (opts.skipSync) {
    return;
  }

  // Live backend sync on tab open
  try {
    if (tabNumber === 3 && state.profileId && state.selectedCrop) {
      const advRes = await getAdvisoryByProfileAPI(state.profileId);
      state.advisoryStages = advRes.advisoryStages;
      state.yieldPrediction = advRes.yieldPrediction;
      renderTab3Advisory();
    } else if (tabNumber === 5 && state.profileId && state.selectedCrop) {
      const yRes = await getYieldByProfileAPI(state.profileId);
      state.yieldPrediction = yRes.yieldPrediction;
      renderTab5Yield();
    } else if (tabNumber === 6) {
      const cropId = state.selectedCrop ? state.selectedCrop.id : "soybean";
      state.mandiData = await getMandiPricesAPI({ cropId, district: state.soilProfile.district });
      renderTab6Mandi();
    }
  } catch (err) {
    console.warn("Tab sync warning:", err);
  }
}
window.switchTab = switchTab;

/* ==========================================================================
   8. TAB 1: FARM & SOIL PROFILE (3 MODES + STRICT VALIDATION GATE)
   ========================================================================== */
function initTab1SoilListeners() {
  // Season toggle buttons
  document.querySelectorAll(".season-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.soilProfile.season = btn.dataset.season;
      document.querySelectorAll(".season-btn").forEach((b) => {
        const active = b.dataset.season === state.soilProfile.season;
        b.className = active
          ? "season-btn btn-touch rounded-xl border-2 border-[#15803D] bg-emerald-50 text-[#15803D] font-bold text-xs sm:text-sm"
          : "season-btn btn-touch rounded-xl border border-slate-200 bg-white text-slate-700 font-semibold text-xs sm:text-sm hover:bg-slate-50";
      });
      renderHeaderProfile();
    });
  });

  // Live Soil Nutrition Status Badges inside Mode 1.B Manual Input
  ["inputN", "inputP", "inputK", "inputPh"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener("input", updateNutrientBadges);
  });

  // Quick MP Soil Zone Presets inside Mode 1.B
  document.querySelectorAll(".soil-preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const pKey = btn.dataset.preset;
      const preset = SOIL_PRESETS[pKey];
      if (!preset) return;
      document.getElementById("inputN").value = preset.N;
      document.getElementById("inputP").value = preset.P;
      document.getElementById("inputK").value = preset.K;
      document.getElementById("inputPh").value = preset.pH;
      if (preset.irrigation) {
        document.getElementById("irrigationSelect").value = preset.irrigation;
        state.soilProfile.irrigation = preset.irrigation;
      }
      document.querySelectorAll(".soil-preset-btn").forEach((b) => {
        const active = b === btn;
        b.className = active
          ? "soil-preset-btn px-2.5 py-1.5 rounded-lg border-2 border-[#15803D] bg-emerald-100 text-[#15803D] text-[11px] font-bold transition"
          : "soil-preset-btn px-2.5 py-1.5 rounded-lg border border-slate-300 bg-white hover:border-[#15803D] hover:bg-emerald-50 text-[11px] font-semibold text-slate-700 transition";
      });
      clearSoilQuarantineAlert();
      updateNutrientBadges();
      showToast(`Loaded "${preset.label}" soil profile (N=${preset.N}, P=${preset.P}, K=${preset.K}, pH=${preset.pH})`, "info");
    });
  });

  // Preferred Crop Focus / Diversification Selector (Section 1.B)
  document.querySelectorAll(".crop-goal-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.soilProfile.cropGoal = btn.dataset.goal || "All";
      document.querySelectorAll(".crop-goal-btn").forEach((b) => {
        const active = b === btn;
        b.className = active
          ? "crop-goal-btn px-3 py-1.5 rounded-lg border-2 border-[#15803D] bg-emerald-100 text-[#15803D] text-xs font-bold"
          : "crop-goal-btn px-3 py-1.5 rounded-lg border border-slate-300 bg-white text-slate-700 text-xs font-semibold";
      });
    });
  });

  const incAllEl = document.getElementById("includeAllSeasonsCheck");
  if (incAllEl) {
    incAllEl.addEventListener("change", () => {
      state.soilProfile.includeAllSeasons = incAllEl.checked;
    });
  }

  // Live header update for district & plot area
  document.getElementById("districtSelect").addEventListener("change", (e) => {
    state.soilProfile.district = e.target.value;
    updateEasyModeSummary();
    renderHeaderProfile();
  });

  document.getElementById("plotAreaInput").addEventListener("input", (e) => {
    const val = parseFloat(e.target.value);
    if (!Number.isNaN(val) && val > 0) {
      syncPlotAreaControls(val, "input");
      renderHeaderProfile();
      if (state.recommendations && state.recommendations.length) {
        renderCropRecommendations();
      }
    }
  });

  const plotSliderEl = document.getElementById("plotAreaSlider");
  if (plotSliderEl) {
    plotSliderEl.addEventListener("input", (e) => {
      syncPlotAreaControls(e.target.value, "slider");
      renderHeaderProfile();
      if (state.recommendations && state.recommendations.length) {
        renderCropRecommendations();
      }
    });
  }

  document.querySelectorAll(".area-quick-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const val = parseFloat(btn.dataset.area);
      if (!Number.isNaN(val) && val > 0) {
        syncPlotAreaControls(val, "quick");
        renderHeaderProfile();
        if (state.recommendations && state.recommendations.length) {
          renderCropRecommendations();
        }
      }
    });
  });

  document.getElementById("irrigationSelect").addEventListener("change", (e) => {
    state.soilProfile.irrigation = e.target.value;
  });

  // 3-Mode Switcher
  document.querySelectorAll(".soil-mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      setSoilInputMode(btn.dataset.soilMode);
    });
  });

  // Visual Soil Color Tiles synced with Easy Mode dropdown
  document.querySelectorAll(".soil-tile-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const soilVal = btn.dataset.soil;
      const sel = document.getElementById("easySoilType");
      if (sel && Array.from(sel.options).some((o) => o.value === soilVal)) {
        sel.value = soilVal;
      }
      syncSoilVisualTiles(soilVal);
      updateEasyModeSummary();
    });
  });

  // Easy Mode dropdowns
  document.getElementById("easySoilType").addEventListener("change", (e) => {
    syncSoilVisualTiles(e.target.value);
    updateEasyModeSummary();
  });
  document.getElementById("easyPrevCrop").addEventListener("change", updateEasyModeSummary);

  // Mode 1: Soil Health Card Drag & Drop + Simulated OCR
  const soilDropzone = document.getElementById("soilDropzone");
  const soilFileInput = document.getElementById("soilCardFileInput");
  document.getElementById("browseSoilCardBtn").addEventListener("click", () => soilFileInput.click());

  soilDropzone.addEventListener("click", (e) => {
    if (e.target.closest("button")) return;
    soilFileInput.click();
  });

  soilDropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    soilDropzone.classList.add("dropzone-active");
  });
  soilDropzone.addEventListener("dragleave", () => soilDropzone.classList.remove("dropzone-active"));
  soilDropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    soilDropzone.classList.remove("dropzone-active");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleSoilCardFile(e.dataTransfer.files[0]);
    }
  });

  soilFileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      handleSoilCardFile(e.target.files[0]);
    }
  });

  document.getElementById("loadSampleSoilCardBtn").addEventListener("click", async () => {
    const svgDataUrl = createSampleSoilCardDataUrl(state.soilProfile.district);
    document.getElementById("soilCardPreviewImg").src = svgDataUrl;
    document.getElementById("soilCardFileName").textContent = `Govt_SHC_${state.soilProfile.district}_Sample.png`;
    document.getElementById("soilCardPreviewBox").classList.remove("hidden");
    document.getElementById("soilOcrResults").classList.add("hidden");
    document.getElementById("soilOcrStatusText").textContent = "Sample card loaded. Tap 'Scan Soil Card' to extract NPK & pH via /api/shc-ocr.";
    state.ocrScannedData = null;
    clearSoilQuarantineAlert();

    // Render sample SVG onto a real PNG Blob so POST /api/shc-ocr receives a valid PNG File
    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement("canvas");
      canvas.width = 360;
      canvas.height = 220;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(img, 0, 0);
      canvas.toBlob((blob) => {
        if (blob) {
          window._selectedSoilCardFile = new File([blob], `Govt_SHC_${state.soilProfile.district}_Sample.png`, { type: "image/png" });
        }
      }, "image/png");
    };
    img.src = svgDataUrl;
  });

  document.getElementById("runSoilOcrBtn").addEventListener("click", async () => {
    if (!window._selectedSoilCardFile) {
      return showSoilQuarantineAlert("ERR_NO_CARD_IMAGE", "Please upload or load a Soil Health Card photo first.");
    }
    const btn = document.getElementById("runSoilOcrBtn");
    const statusText = document.getElementById("soilOcrStatusText");
    btn.disabled = true;
    statusText.textContent = "Scanning Soil Health Card via /api/shc-ocr...";
    statusText.classList.add("ocr-scan-bar");

    try {
      const res = await shcOcrAPI(window._selectedSoilCardFile, state.soilProfile.district);
      const extracted = res.extracted || { N: res.N, P: res.P, K: res.K, pH: res.pH };

      state.ocrScannedData = extracted;
      document.getElementById("ocrValN").textContent = extracted.N;
      document.getElementById("ocrValP").textContent = extracted.P;
      document.getElementById("ocrValK").textContent = extracted.K;
      document.getElementById("ocrValPh").textContent = extracted.pH;
      document.getElementById("soilOcrResults").classList.remove("hidden");

      document.getElementById("inputN").value = extracted.N;
      document.getElementById("inputP").value = extracted.P;
      document.getElementById("inputK").value = extracted.K;
      document.getElementById("inputPh").value = extracted.pH;
      updateNutrientBadges();

      statusText.textContent = "OCR Scan Complete — N, P, K, and pH extracted via backend.";
      clearSoilQuarantineAlert();
      showToast("Soil Health Card OCR values extracted!", "success");
    } catch (err) {
      showSoilQuarantineAlert(err.code || "ERR_SHC_OCR", err.message, err.request_id);
      statusText.textContent = "OCR scan rejected by validation gate.";
    } finally {
      statusText.classList.remove("ocr-scan-bar");
      btn.disabled = false;
    }
  });

  // Tab 1 Submit + Backend HTTP 422 Quarantine Gate
  document.getElementById("soilProfileForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    clearSoilQuarantineAlert();

    const plotRaw = document.getElementById("plotAreaInput").value.trim();
    const district = document.getElementById("districtSelect").value;
    const irrigation = document.getElementById("irrigationSelect").value;
    const plotArea = plotRaw === "" ? "" : Number(plotRaw);

    let payload = {
      userIdentifier: state.user ? state.user.identifier : "anonymous",
      farmer_id: state.user ? state.user.farmer_id : "1",
      plotArea,
      district,
      irrigation,
      season: state.soilProfile.season,
      cropGoal: state.soilProfile.cropGoal || "All",
      includeAllSeasons: state.soilProfile.includeAllSeasons !== false,
    };

    if (state.soilMode === "manual") {
      const nRaw = document.getElementById("inputN").value.trim();
      const pRaw = document.getElementById("inputP").value.trim();
      const kRaw = document.getElementById("inputK").value.trim();
      const phRaw = document.getElementById("inputPh").value.trim();
      payload = {
        ...payload,
        input_mode: "manual",
        isEstimated: false,
        N: nRaw === "" ? "" : Number(nRaw),
        P: pRaw === "" ? "" : Number(pRaw),
        K: kRaw === "" ? "" : Number(kRaw),
        pH: phRaw === "" ? "" : Number(phRaw),
      };
    } else if (state.soilMode === "ocr") {
      if (!state.ocrScannedData) {
        return showSoilQuarantineAlert(
          "ERR_SOIL_CARD_NOT_SCANNED",
          "Please upload or load a Soil Health Card photo and click 'Scan Soil Card' before proceeding."
        );
      }
      payload = {
        ...payload,
        input_mode: "shc_ocr",
        isEstimated: false,
        ...state.ocrScannedData,
      };
    } else {
      const soilType = document.getElementById("easySoilType").value;
      const prevCrop = document.getElementById("easyPrevCrop").value;
      const estimated = computeEasyBaseline(district, soilType, prevCrop);
      payload = {
        ...payload,
        input_mode: "no_card",
        isEstimated: true,
        soilType,
        prevCrop,
        ...estimated,
      };
    }

    const btn = document.getElementById("saveSoilAndRecommendBtn");
    const origBtnHtml = btn.innerHTML;
    btn.disabled = true;
    btn.classList.add("opacity-75", "cursor-wait");
    btn.innerHTML = "<span>⏳ Analyzing Soil &amp; Ranking AI Crops...</span>";
    try {
      const recRes = await recommendCropAPI(payload);
      state.profileId = recRes.profile_id || state.profileId;
      state.recommendations = recRes.recommendations;
      state.expandedRecommendations = recRes.expandedRecommendations || recRes.recommendations || [];
      state.globalTop3 = recRes.globalTop3 || [];
      state.tab2Category = (payload.cropGoal && payload.cropGoal !== "All") ? payload.cropGoal : "All";
      state.selectedModel = normalizeModelChoice(recRes.selectedModel || "ensemble");
      state.selectedCrop = null;
      state.advisoryStages = [];
      state.completedAdvisoryIds.clear();
      state.yieldPrediction = null;
      state.soilProfile = {
        ...state.soilProfile,
        ...(recRes.validatedSoil || payload),
      };
      state.completedSteps = new Set([1]);

      renderHeaderProfile();
      renderCropRecommendations();
      renderTab3Advisory();
      renderTab5Yield();
      await switchTab(2, { skipSync: true });
      const countShown = state.expandedRecommendations.length || state.recommendations.length;
      showToast(`Profile #${state.profileId || ""} saved! Found ${countShown} tailored crops.`, "success");
    } catch (err) {
      // Preserve user inputs and render HTTP 422 Quarantine alert
      showSoilQuarantineAlert(err.code || "ERR_VALIDATION", err.message, err.request_id);
    } finally {
      btn.disabled = false;
      btn.classList.remove("opacity-75", "cursor-wait");
      btn.innerHTML = origBtnHtml;
    }
  });
}

function setSoilInputMode(mode) {
  state.soilMode = mode;
  clearSoilQuarantineAlert();

  document.querySelectorAll(".soil-mode-btn").forEach((b) => {
    const active = b.dataset.soilMode === mode;
    b.className = active
      ? "soil-mode-btn btn-touch px-3 py-2.5 rounded-xl border-2 border-[#15803D] bg-emerald-50 text-[#15803D] font-bold text-xs sm:text-sm text-left justify-start"
      : "soil-mode-btn btn-touch px-3 py-2.5 rounded-xl border border-slate-200 bg-white text-slate-700 font-semibold text-xs sm:text-sm text-left justify-start";
  });

  document.getElementById("soilPanelOcr").classList.toggle("hidden", mode !== "ocr");
  document.getElementById("soilPanelManual").classList.toggle("hidden", mode !== "manual");
  document.getElementById("soilPanelEasy").classList.toggle("hidden", mode !== "easy");
}

function handleSoilCardFile(file) {
  clearSoilQuarantineAlert();
  const validMime = ["image/jpeg", "image/png"].includes(file.type);
  const validExt = /\.(jpe?g|png)$/i.test(file.name);
  if (!validMime && !validExt) {
    return showSoilQuarantineAlert("ERR_INVALID_CARD_IMAGE", "Only JPG or PNG photos are accepted for Soil Health Card scanning.");
  }
  if (file.size === 0) {
    return showSoilQuarantineAlert("ERR_EMPTY_FILE", "The selected file is 0 bytes (empty). Please select a valid photo.");
  }

  window._selectedSoilCardFile = file;
  const reader = new FileReader();
  reader.onload = (ev) => {
    document.getElementById("soilCardPreviewImg").src = ev.target.result;
    document.getElementById("soilCardFileName").textContent = file.name;
    document.getElementById("soilCardPreviewBox").classList.remove("hidden");
    document.getElementById("soilOcrResults").classList.add("hidden");
    document.getElementById("soilOcrStatusText").textContent = "Photo ready. Tap 'Scan Soil Card' to run OCR extraction.";
    state.ocrScannedData = null;
  };
  reader.readAsDataURL(file);
}

function computeEasyBaseline(district, soilType, prevCrop) {
  const distMeta = MP_ALL_DISTRICTS.find(([d]) => d === district);
  const zone = distMeta ? distMeta[1] : "Malwa Plateau";
  const zoneBase = ZONE_SOIL_BASELINES[zone] || ZONE_SOIL_BASELINES["Malwa Plateau"];
  const base = zoneBase[soilType] || zoneBase["Black Cotton Soil"];
  const adj = PREV_CROP_ADJUSTMENT[prevCrop] || { N: 0, P: 0, K: 0 };
  return {
    N: Math.max(80, base.N + adj.N),
    P: Math.max(10, base.P + adj.P),
    K: Math.max(120, base.K + adj.K),
    pH: base.pH,
  };
}

function updateEasyModeSummary() {
  const district = document.getElementById("districtSelect").value;
  const soilType = document.getElementById("easySoilType").value;
  const prevCrop = document.getElementById("easyPrevCrop").value;
  const distMeta = MP_ALL_DISTRICTS.find(([d]) => d === district);
  const zone = distMeta ? distMeta[1] : "Malwa Plateau";
  computeEasyBaseline(district, soilType, prevCrop);

  const msg =
    state.lang === "hi"
      ? `✅ <strong>${district} (${zone})</strong> की मिट्टी के अनुसार सेट — लैब रिपोर्ट की ज़रूरत नहीं।`
      : state.lang === "hinglish"
        ? `✅ <strong>${district} (${zone})</strong> ki mitti ke liye taiyar — lab report ki zaroorat nahi.`
        : `✅ Ready for <strong>${district} (${zone})</strong> soil — no lab report needed.`;

  document.getElementById("easyBaselineSummary").innerHTML = `
    <span>${msg}</span>
    <span class="px-2 py-0.5 rounded bg-emerald-100 text-[#15803D] font-bold">Auto-Ready</span>
  `;
}

function showSoilQuarantineAlert(code, msg, requestId = null) {
  const box = document.getElementById("soilQuarantineAlert");
  document.getElementById("soilErrorCode").textContent = code;
  const reqEl = document.getElementById("soilRequestId");
  if (reqEl) {
    if (requestId) {
      reqEl.textContent = requestId;
      reqEl.classList.remove("hidden");
    } else {
      reqEl.classList.add("hidden");
    }
  }
  document.getElementById("soilErrorMsg").textContent = msg;
  box.classList.remove("hidden");
  box.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function clearSoilQuarantineAlert() {
  document.getElementById("soilQuarantineAlert").classList.add("hidden");
  const reqEl = document.getElementById("soilRequestId");
  if (reqEl) reqEl.classList.add("hidden");
}

function createSampleSoilCardDataUrl(district) {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="360" height="220" viewBox="0 0 360 220">
    <rect width="360" height="220" rx="12" fill="#F0FDF4" stroke="#15803D" stroke-width="3"/>
    <rect width="360" height="42" rx="10" fill="#15803D"/>
    <text x="18" y="26" fill="#FFFFFF" font-family="sans-serif" font-size="14" font-weight="bold">GOVT. SOIL HEALTH CARD • ${district.toUpperCase()}, MP</text>
    <text x="18" y="70" fill="#0F172A" font-family="sans-serif" font-size="12" font-weight="bold">Farmer: Ramesh Patel | Khasra: 142/2</text>
    <rect x="18" y="88" width="150" height="46" rx="6" fill="#FFFFFF" stroke="#CBD5E1"/>
    <text x="28" y="107" fill="#64748B" font-family="sans-serif" font-size="11">Available Nitrogen (N)</text>
    <text x="28" y="125" fill="#15803D" font-family="sans-serif" font-size="14" font-weight="bold">227 kg/ha</text>
    <rect x="188" y="88" width="154" height="46" rx="6" fill="#FFFFFF" stroke="#CBD5E1"/>
    <text x="198" y="107" fill="#64748B" font-family="sans-serif" font-size="11">Available Phosphorus (P)</text>
    <text x="198" y="125" fill="#15803D" font-family="sans-serif" font-size="14" font-weight="bold">27 kg/ha</text>
    <rect x="18" y="148" width="150" height="46" rx="6" fill="#FFFFFF" stroke="#CBD5E1"/>
    <text x="28" y="167" fill="#64748B" font-family="sans-serif" font-size="11">Available Potassium (K)</text>
    <text x="28" y="185" fill="#15803D" font-family="sans-serif" font-size="14" font-weight="bold">325 kg/ha</text>
    <rect x="188" y="148" width="154" height="46" rx="6" fill="#FFFFFF" stroke="#CBD5E1"/>
    <text x="198" y="167" fill="#64748B" font-family="sans-serif" font-size="11">Soil Reaction (pH)</text>
    <text x="198" y="185" fill="#15803D" font-family="sans-serif" font-size="14" font-weight="bold">7.3 (Neutral)</text>
  </svg>`;
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
}

/* ==========================================================================
   9. TAB 2: CHOOSE CROP (MULTI-CROP AI RECOMMENDATION)
   ========================================================================== */
function setTab2Category(cat) {
  state.tab2Category = cat || "All";
  state.tab2ShowAll = cat && cat !== "All" ? true : false;
  renderCropRecommendations();
}
window.setTab2Category = setTab2Category;

function toggleTab2ShowAll() {
  state.tab2ShowAll = !state.tab2ShowAll;
  renderCropRecommendations();
}
window.toggleTab2ShowAll = toggleTab2ShowAll;

function renderCropRecommendations() {
  const sp = state.soilProfile;
  const distMeta = MP_ALL_DISTRICTS.find(([d]) => d === sp.district);
  const zone = distMeta ? distMeta[1] : "Malwa Plateau";
  document.getElementById("tab2ContextPill").innerHTML = `
    ${sp.district} (${zone}) • ${sp.season} • ${sp.plotArea} ha • pH ${sp.pH} ${sp.isEstimated ? '<span class="ml-1 text-[#D97706]">(Estimated)</span>' : ""}
  `;

  // Sync active category filter pill UI
  document.querySelectorAll(".tab2-cat-btn").forEach((b) => {
    const active = (b.dataset.category || "All") === state.tab2Category;
    b.className = active
      ? "tab2-cat-btn px-3 py-1.5 rounded-lg text-xs font-bold bg-[#15803D] text-white"
      : "tab2-cat-btn px-3 py-1.5 rounded-lg text-xs font-semibold bg-slate-100 text-slate-700 hover:bg-slate-200";
  });

  // Render clickable Global 25-Crop Top-3 Strip
  const globalStrip = document.getElementById("globalTop3Strip");
  if (globalStrip) {
    if (Array.isArray(state.globalTop3) && state.globalTop3.length > 0) {
      globalStrip.classList.remove("hidden");
      globalStrip.innerHTML = `
        <span class="font-bold text-slate-700">🌍 Global 25-Crop AI Soil Matches (Click to select):</span>
        ${state.globalTop3
          .map((g, i) => {
            const btnStyle = i === 0
              ? "bg-emerald-100 text-[#15803D] border-emerald-300 font-bold hover:bg-emerald-200"
              : "bg-slate-100 text-slate-700 border-slate-200 font-semibold hover:bg-slate-200";
            if (g.cropId) {
              return `<button type="button" onclick="selectRecommendedCrop('${g.cropId}', this)" class="px-2.5 py-1 rounded-full border ${btnStyle} transition cursor-pointer">${g.crop} (${g.confidence}%) →</button>`;
            }
            return `<span class="px-2.5 py-1 rounded-full border ${btnStyle}">${g.crop} (${g.confidence}%)</span>`;
          })
          .join("")}
      `;
    } else {
      globalStrip.classList.add("hidden");
    }
  }

  const rawPool =
    Array.isArray(state.expandedRecommendations) && state.expandedRecommendations.length > 0
      ? state.expandedRecommendations
      : state.recommendations;

  let filtered = rawPool.filter((c) => {
    if (state.tab2Category === "All") return true;
    return (c.category || "Field Crops") === state.tab2Category;
  });

  const waterRank = { Low: 1, "Low-Medium": 2, Medium: 3, "Medium-High": 4, High: 5 };
  filtered = [...filtered].sort((a, b) => {
    if (state.tab2Sort === "profit") return (b.estimatedNetProfitPerHa || 0) - (a.estimatedNetProfitPerHa || 0);
    if (state.tab2Sort === "cost") return (a.estimatedCostPerHa || 0) - (b.estimatedCostPerHa || 0);
    if (state.tab2Sort === "water") return (waterRank[a.waterNeed] || 3) - (waterRank[b.waterNeed] || 3);
    return (b.confidence || 0) - (a.confidence || 0);
  });

  const showAll = state.tab2ShowAll || state.tab2Category !== "All";
  const visibleCrops = showAll ? filtered : filtered.slice(0, 3);

  const countBadge = document.getElementById("tab2ResultCountBadge");
  if (countBadge) {
    countBadge.textContent = `${visibleCrops.length} / ${filtered.length} ${uiText("lblCropOptions")}`;
  }

  const showMoreWrap = document.getElementById("tab2ShowMoreWrap");
  const showMoreBtn = document.getElementById("tab2ShowMoreBtn");
  if (showMoreWrap && showMoreBtn) {
    if (state.tab2Category === "All" && filtered.length > 3) {
      showMoreWrap.classList.remove("hidden");
      const extra = filtered.length - 3;
      if (state.lang === "hi") {
        showMoreBtn.textContent = state.tab2ShowAll ? "कम फसलें दिखाएं (शीर्ष 3)" : `+ ${extra} और फसलें देखें`;
      } else if (state.lang === "hinglish") {
        showMoreBtn.textContent = state.tab2ShowAll ? "Sirf Top 3 Fasalein Dikhayein" : `+ ${extra} Aur Fasalein Dekhein`;
      } else {
        showMoreBtn.textContent = state.tab2ShowAll ? "Show Top 3 Only" : `+ See More Crops (${extra} more)`;
      }
    } else {
      showMoreWrap.classList.add("hidden");
    }
  }

  const grid = document.getElementById("cropRecommendationsGrid");
  if (filtered.length === 0) {
    grid.innerHTML = `
      <div class="col-span-full p-8 text-center ks-card space-y-3">
        <p class="text-sm font-bold text-slate-700">No crops under "${state.tab2Category}" matched your current filter.</p>
        <button type="button" onclick="setTab2Category('All')" class="px-4 py-2 rounded-xl bg-[#15803D] text-white text-xs font-bold">
          ${uiText("catAll")} (${rawPool.length})
        </button>
      </div>
    `;
    return;
  }

  grid.innerHTML = visibleCrops
    .map((crop, idx) => {
      const isSelected = state.selectedCrop && state.selectedCrop.id === crop.id;
      const top1Label =
        state.tab2Sort === "profit"
          ? "💰 #1 Profit"
          : state.tab2Sort === "cost"
            ? "💵 #1 Low Cost"
            : state.tab2Sort === "water"
              ? "💧 #1 Low Water"
              : uiText("lblBestChoice");
      const rankBadge = idx === 0 ? top1Label : idx < 3 ? `#${idx + 1} ${uiText("lblTopOption")}` : `#${idx + 1} ${uiText("lblOption")}`;
      const waterBadgeColor =
        crop.waterNeed === "Low"
          ? "text-[#15803D]"
          : (crop.waterNeed || "").includes("High")
            ? "text-[#D97706]"
            : "text-sky-700";
      const npk = crop.fertilizerDosage && crop.fertilizerDosage.perHectareKg
        ? `Urea ${Math.round(crop.fertilizerDosage.perHectareKg.Urea)} kg • DAP ${Math.round(crop.fertilizerDosage.perHectareKg.DAP)} kg • MOP ${Math.round(crop.fertilizerDosage.perHectareKg.MOP)} kg/ha`
        : null;
      const simpleReasons = (crop.reasons || []).slice(0, 2);
      const plotHa = Number(state.soilProfile.plotArea) || 1;
      const totalFarmProfit = Math.round((crop.estimatedNetProfitPerHa || 0) * plotHa);

      return `
        <article class="ks-card ks-card-interactive p-5 sm:p-6 flex flex-col justify-between ${
          isSelected ? "ring-2 ring-[#15803D] border-[#15803D] bg-emerald-50/25" : ""
        }">
          <div class="space-y-4">
            <div class="flex items-center justify-between gap-2">
              <span class="px-3 py-1 rounded-full text-xs font-bold ${
                idx === 0 ? "bg-[#15803D] text-white" : idx < 3 ? "bg-emerald-100 text-[#15803D]" : "bg-slate-100 text-slate-700"
              }">${rankBadge}</span>
              <div class="flex items-center gap-1.5">
                <span class="text-xs font-extrabold text-[#15803D]">
                  ${crop.confidence}${uiText("lblSuitable")}
                </span>
                <button
                  type="button"
                  onclick="event.stopPropagation(); speakCropSummary('${crop.id}')"
                  title="Listen / सुनें"
                  class="w-7 h-7 rounded-full bg-emerald-50 border border-emerald-200 hover:bg-emerald-100 text-xs flex items-center justify-center cursor-pointer transition"
                >🔊</button>
              </div>
            </div>

            <div>
              <h3 class="text-xl font-extrabold text-slate-900 leading-snug">${crop.shortName || crop.name}</h3>
              <p class="text-sm text-slate-600 mt-0.5">
                <span class="font-bold text-slate-800">${crop.hindiName}</span>
                • ${crop.season}
                • <span class="font-semibold ${waterBadgeColor}">💧 ${crop.waterNeed} ${uiText("lblWater")}</span>
              </p>
            </div>

            <div class="grid grid-cols-2 gap-2.5 text-xs">
              <div class="p-3.5 rounded-xl bg-emerald-50 border border-emerald-200">
                <div class="text-slate-600 text-[11px] font-medium">💰 ${uiText("lblExpProfit")}</div>
                <div class="font-extrabold text-lg text-[#15803D] mt-0.5">₹${crop.estimatedNetProfitPerHa.toLocaleString("en-IN")}/ha</div>
                <div class="text-[11px] font-semibold text-emerald-800 mt-0.5">${plotHa} ha: ~₹${totalFarmProfit.toLocaleString("en-IN")}</div>
              </div>
              <div class="p-3.5 rounded-xl bg-slate-50 border border-slate-200">
                <div class="text-slate-600 text-[11px] font-medium">💵 ${uiText("lblFarmCost")}</div>
                <div class="font-bold text-lg text-slate-800 mt-0.5">₹${crop.estimatedCostPerHa.toLocaleString("en-IN")}/ha</div>
              </div>
            </div>

            <details class="rounded-xl bg-slate-50 border border-slate-200 px-3 py-2.5 text-xs text-slate-600">
              <summary class="cursor-pointer font-semibold text-slate-700 select-none">${uiText("lblFertDetails")}</summary>
              <div class="mt-2 space-y-1.5 text-xs border-t border-slate-200 pt-2">
                ${simpleReasons.length ? `<ul class="list-disc pl-4 space-y-1">${simpleReasons.map((r) => `<li>${r}</li>`).join("")}</ul>` : ""}
                ${npk ? `<div class="pt-1"><strong>Fertilizer:</strong> ${npk}</div>` : ""}
              </div>
            </details>
          </div>

          <button
            type="button"
            onclick="selectRecommendedCrop('${crop.id}', this)"
            class="mt-5 w-full btn-touch rounded-xl font-bold text-base ${
              isSelected
                ? "bg-[#10B981] text-white"
                : "bg-[#15803D] hover:bg-[#166534] text-white"
            }"
          >
            ${isSelected ? uiText("lblChosenBtn") : uiText("lblChooseCropBtn")}
          </button>
        </article>
      `;
    })
    .join("");
}

let _isSelectingCrop = false;
async function selectRecommendedCrop(cropId, triggerBtn = null) {
  if (_isSelectingCrop) return;
  const chosen =
    (state.expandedRecommendations || []).find((c) => c.id === cropId) ||
    state.recommendations.find((c) => c.id === cropId) ||
    CROP_CATALOG[cropId];
  if (!chosen) {
    showToast("Could not find crop details. Please try another crop.", "error");
    return;
  }

  _isSelectingCrop = true;
  const origBtnHtml = triggerBtn ? triggerBtn.innerHTML : null;
  if (triggerBtn) {
    triggerBtn.disabled = true;
    triggerBtn.classList.add("opacity-75", "cursor-wait");
    triggerBtn.innerHTML = "⏳ Saving Crop &amp; Loading Advisory...";
  }

  state.selectedCrop = chosen;
  state.completedSteps.add(2);
  state.completedAdvisoryIds.clear();

  const leafSel = document.getElementById("leafCropSelect");
  if (leafSel && chosen.shortName) {
    const cleanLeafVal = chosen.shortName.split("(")[0].trim();
    const matchOpt = Array.from(leafSel.options).find(
      (o) => o.value.toLowerCase() === cleanLeafVal.toLowerCase() || o.value.toLowerCase() === chosen.id
    );
    if (matchOpt) leafSel.value = matchOpt.value;
  }

  try {
    if (!USE_MOCK_API) {
      if (!state.profileId) {
        const recRes = await recommendCropAPI({
          ...state.soilProfile,
          input_mode: state.soilProfile.isEstimated ? "no_card" : "manual",
        });
        state.profileId = recRes.profile_id || state.profileId;
      }

      try {
        await selectCropAPI(state.profileId, chosen.shortName || chosen.name);
      } catch (selErr) {
        if (selErr && selErr.status === 404) {
          // Recover seamlessly if profile_id was stale in storage
          const recRes = await recommendCropAPI({
            ...state.soilProfile,
            input_mode: state.soilProfile.isEstimated ? "no_card" : "manual",
          });
          state.profileId = recRes.profile_id || state.profileId;
          await selectCropAPI(state.profileId, chosen.shortName || chosen.name);
        } else {
          throw selErr;
        }
      }
    }
    const [advAndYield, mandiData] = await Promise.all([
      state.profileId
        ? getAdvisoryByProfileAPI(state.profileId)
        : getAdvisoryAndYieldAPI({ cropId: chosen.id, soilProfile: state.soilProfile }),
      getMandiPricesAPI({ cropId: chosen.id, district: state.soilProfile.district }),
    ]);

    state.advisoryStages = advAndYield.advisoryStages;
    state.yieldPrediction = advAndYield.yieldPrediction;
    state.mandiData = mandiData;
  } catch (err) {
    showToast(`Failed to sync crop selection: ${err.message}`, "error");
    return;
  } finally {
    _isSelectingCrop = false;
    if (triggerBtn) {
      triggerBtn.disabled = false;
      triggerBtn.classList.remove("opacity-75", "cursor-wait");
      if (origBtnHtml !== null) triggerBtn.innerHTML = origBtnHtml;
    }
  }

  state.compareCommodityKey = chosen.id;
  if (MP_MANDI_DIRECTORY[state.soilProfile.district]) {
    state.bhavMandiKey = state.soilProfile.district;
  }

  renderHeaderProfile();
  renderCropRecommendations();
  renderTab3Advisory();
  renderTab5Yield();
  renderTab6Mandi();

  showToast(`Selected ${chosen.shortName || chosen.name}! Saved to profile #${state.profileId || "-"}.`, "success");
  await switchTab(3, { skipSync: true });
}
window.selectRecommendedCrop = selectRecommendedCrop;

/* ==========================================================================
   10. TAB 3: STAGE-WISE CROP ADVISORY
   ========================================================================== */
function renderTab3Advisory() {
  const noCropAlert = document.getElementById("tab3NoCropAlert");
  const container = document.getElementById("advisoryCardsContainer");
  const badge = document.getElementById("advisoryProgressBadge");
  const barFill = document.getElementById("advisoryProgressBarFill");

  if (!state.selectedCrop) {
    noCropAlert.classList.remove("hidden");
    container.innerHTML = "";
    badge.textContent = `0 / 4 ${uiText("lblStagesDone")}`;
    if (barFill) barFill.style.width = "0%";
    return;
  }

  noCropAlert.classList.add("hidden");
  const totalStages = Math.max(1, state.advisoryStages.length || 4);
  const doneCount = state.completedAdvisoryIds.size;
  badge.textContent = `${doneCount} / ${totalStages} ${uiText("lblStagesDone")}`;
  if (barFill) {
    barFill.style.width = `${Math.min(100, Math.round((doneCount / totalStages) * 100))}%`;
  }

  container.innerHTML = state.advisoryStages
    .map((stage, index) => {
      const checked = state.completedAdvisoryIds.has(stage.id);
      const isAlert = Boolean(stage.isAlert);

      const cardClasses = isAlert
        ? "rounded-2xl border-2 border-amber-400 bg-amber-50/90 p-5 shadow-sm"
        : `ks-card p-5 transition-colors ${checked ? "border-emerald-300 bg-emerald-50/30" : ""}`;

      return `
        <article class="${cardClasses}">
          <div class="flex flex-col sm:flex-row sm:items-start justify-between gap-4">
            <div class="flex items-start gap-3.5 flex-1">
              <div class="w-9 h-9 rounded-xl flex items-center justify-center font-extrabold text-sm shrink-0 ${
                isAlert
                  ? "bg-[#D97706] text-white"
                  : checked
                    ? "bg-[#10B981] text-white"
                    : "bg-emerald-100 text-[#15803D]"
              }">
                ${isAlert ? "⚠️" : index + 1}
              </div>

              <div class="space-y-2 flex-1">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <div class="flex flex-wrap items-center gap-2">
                    <h3 class="font-extrabold text-base ${isAlert ? "text-amber-950" : "text-slate-900"}">${stage.title}</h3>
                    <span class="px-2.5 py-0.5 rounded-full text-xs font-bold ${
                      isAlert ? "bg-amber-200 text-amber-900" : "bg-slate-100 text-slate-600"
                    }">${stage.timing}</span>
                  </div>
                  <button type="button" onclick="speakSection('tab3_stage', '${stage.id}')" class="px-2.5 py-1 rounded-lg bg-white hover:bg-emerald-50 border border-emerald-200 text-[#15803D] text-xs font-bold cursor-pointer transition shrink-0">
                    🔊 <span data-i18n="listenShortBtn">${uiText("listenShortBtn")}</span>
                  </button>
                </div>

                <p class="text-sm font-medium ${isAlert ? "text-amber-900" : "text-slate-700"}">${stage.summary}</p>

                <details class="text-xs ${isAlert ? "text-amber-900" : "text-slate-600"}">
                  <summary class="cursor-pointer font-semibold underline-offset-2 hover:underline select-none">📋 Step-by-Step Guide</summary>
                  <ul class="mt-2 space-y-1 list-disc pl-4">
                    ${stage.checklist.map((item) => `<li>${item}</li>`).join("")}
                  </ul>
                </details>
              </div>
            </div>

            <label class="inline-flex items-center gap-2.5 px-3.5 py-2.5 rounded-xl border cursor-pointer select-none shrink-0 min-h-[44px] ${
              checked
                ? "bg-emerald-100 border-emerald-300 text-[#15803D] font-bold"
                : "bg-white border-slate-300 text-slate-700 font-semibold hover:bg-slate-50"
            }">
              <input type="checkbox" class="w-5 h-5 accent-[#15803D] rounded" ${checked ? "checked" : ""}
                onchange="toggleAdvisoryStage('${stage.id}')" />
              <span class="text-xs sm:text-sm">${checked ? uiText("lblCompleted") : uiText("lblMarkDone")}</span>
            </label>
          </div>
        </article>
      `;
    })
    .join("");
}

function toggleAdvisoryStage(stageId) {
  let addedNow = false;
  if (state.completedAdvisoryIds.has(stageId)) {
    state.completedAdvisoryIds.delete(stageId);
  } else {
    state.completedAdvisoryIds.add(stageId);
    addedNow = true;
  }

  if (state.completedAdvisoryIds.size >= 2) {
    state.completedSteps.add(3);
  }

  saveSessionToStorage();
  renderTab3Advisory();
  renderLifecycleNavs();
  renderHeaderProfile();

  if (addedNow && state.advisoryStages.length > 0 && state.completedAdvisoryIds.size === state.advisoryStages.length) {
    const celeb = state.lang === "hi"
      ? "🎉 बढ़िया! फसल देखभाल के सभी चरण पूरे हो गए।"
      : state.lang === "hinglish"
        ? "🎉 Badhiya! Fasal dekhbhal ke sabhi steps poore ho gaye."
        : "🎉 Great job! All crop care stages completed.";
    showToast(celeb, "success");
  }
}
window.toggleAdvisoryStage = toggleAdvisoryStage;

/* ==========================================================================
   11. TAB 4: LEAF DISEASE & PEST DETECTION (FILE GATE + CONFIDENCE GATE)
   ========================================================================== */
function initTab4LeafListeners() {
  const dropzone = document.getElementById("leafDropzone");
  const fileInput = document.getElementById("leafFileInput");

  document.getElementById("browseLeafBtn").addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("click", (e) => {
    if (e.target.closest("button")) return;
    fileInput.click();
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dropzone-active");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dropzone-active"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dropzone-active");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleLeafFileValidation(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      handleLeafFileValidation(e.target.files[0]);
    }
  });

  document.getElementById("analyzeUploadedLeafBtn").addEventListener("click", async () => {
    if (!window._selectedLeafFile) return;
    const file = window._selectedLeafFile;
    const errBanner = document.getElementById("leafFileErrorBanner");
    errBanner.classList.add("hidden");
    try {
      const result = await detectDiseaseAPI({ file, fileName: file.name });
      state.completedSteps.add(4);
      renderLifecycleNavs();
      renderDiseaseResult(result);
    } catch (err) {
      document.getElementById("leafFileErrorTitle").textContent = `${err.code || "ERR_FILE_QUARANTINE"} — File Rejected`;
      document.getElementById("leafFileErrorMsg").textContent = err.message;
      errBanner.classList.remove("hidden");
    }
  });
}

function handleLeafFileValidation(file) {
  const errBanner = document.getElementById("leafFileErrorBanner");
  const errTitle = document.getElementById("leafFileErrorTitle");
  const errMsg = document.getElementById("leafFileErrorMsg");
  const previewBox = document.getElementById("leafUploadPreviewBox");

  errBanner.classList.add("hidden");

  // Strict check: Reject 0-byte files
  if (file.size === 0) {
    previewBox.classList.add("hidden");
    window._selectedLeafFile = null;
    errTitle.textContent = "ERR_EMPTY_FILE — Empty 0-Byte File Rejected";
    errMsg.textContent = `"${file.name}" is 0 bytes. Please select a valid leaf photograph.`;
    errBanner.classList.remove("hidden");
    return;
  }

  // Strict check: Accept ONLY JPEG / PNG
  const isAllowedMime = file.type === "image/jpeg" || file.type === "image/png";
  const isAllowedExt = /\.(jpe?g|png)$/i.test(file.name);

  if (!isAllowedMime || !isAllowedExt) {
    previewBox.classList.add("hidden");
    window._selectedLeafFile = null;
    errTitle.textContent = "ERR_UNSUPPORTED_FILE_TYPE — Strictly JPEG / PNG Only";
    errMsg.textContent = `Rejected "${file.name}" (${file.type || "unknown type"}). PDFs, executables (.exe), and other non-image files cannot be analyzed.`;
    errBanner.classList.remove("hidden");
    return;
  }

  window._selectedLeafFile = file;
  const reader = new FileReader();
  reader.onload = (ev) => {
    document.getElementById("leafPreviewImg").src = ev.target.result;
    document.getElementById("leafFileName").textContent = file.name;
    document.getElementById("leafFileMeta").textContent = `${file.type} • ${(file.size / 1024).toFixed(1)} KB`;
    previewBox.classList.remove("hidden");
  };
  reader.readAsDataURL(file);
}

/**
 * Computes a lightweight brightness/contrast check on uploaded image so genuinely
 * pitch-dark or flat blurry photos naturally fall under confidence < 0.60.
 */
async function estimateImageClarity(imgEl) {
  try {
    const canvas = document.createElement("canvas");
    canvas.width = 48;
    canvas.height = 48;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(imgEl, 0, 0, 48, 48);
    const data = ctx.getImageData(0, 0, 48, 48).data;
    let sum = 0;
    let sumSq = 0;
    const pixels = data.length / 4;
    for (let i = 0; i < data.length; i += 4) {
      const lum = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
      sum += lum;
      sumSq += lum * lum;
    }
    const mean = sum / pixels;
    const stdDev = Math.sqrt(Math.max(0, sumSq / pixels - mean * mean));
    if (mean < 32 || stdDev < 12) return 0.45; // Low-light / flat blur
    return 0.87;
  } catch (_) {
    return 0.85;
  }
}

function getSampleLeafSvg(key) {
  const svgs = {
    healthy: `<svg viewBox="0 0 80 80" class="w-14 h-14 shrink-0 rounded-xl bg-emerald-50 border border-emerald-200 p-1">
      <path d="M40 12 C60 22, 62 52, 40 68 C18 52, 20 22, 40 12 Z" fill="#16A34A"/>
      <path d="M40 16 L40 68 M40 32 L52 24 M40 44 L28 36 M40 52 L50 45" stroke="#BBF7D0" stroke-width="2" fill="none"/>
    </svg>`,
    caterpillar: `<svg viewBox="0 0 80 80" class="w-14 h-14 shrink-0 rounded-xl bg-amber-50 border border-amber-200 p-1">
      <path d="M40 12 C56 20, 60 44, 46 64 L40 68 C18 52, 20 22, 40 12 Z" fill="#65A30D"/>
      <circle cx="52" cy="34" r="7" fill="#FEF3C7"/>
      <circle cx="48" cy="48" r="5" fill="#FEF3C7"/>
      <path d="M28 40 Q36 33 44 40" stroke="#78350F" stroke-width="4" stroke-linecap="round" fill="none"/>
    </svg>`,
    diabrotica: `<svg viewBox="0 0 80 80" class="w-14 h-14 shrink-0 rounded-xl bg-rose-50 border border-rose-200 p-1">
      <path d="M40 12 C60 22, 62 52, 40 68 C18 52, 20 22, 40 12 Z" fill="#15803D"/>
      <circle cx="33" cy="34" r="3" fill="#FFF1F2"/>
      <circle cx="46" cy="40" r="3.2" fill="#FFF1F2"/>
      <circle cx="38" cy="51" r="2.8" fill="#FFF1F2"/>
      <circle cx="44" cy="27" r="2.5" fill="#FFF1F2"/>
      <ellipse cx="47" cy="48" rx="4" ry="5" fill="#CA8A04" stroke="#1E293B" stroke-width="1"/>
    </svg>`,
    blurry: `<svg viewBox="0 0 80 80" class="w-14 h-14 shrink-0 rounded-xl bg-slate-800 border border-slate-600 p-1">
      <path d="M40 16 C56 26, 56 50, 40 64 C24 50, 24 26, 40 16 Z" fill="#334155" opacity="0.7"/>
      <text x="40" y="45" text-anchor="middle" fill="#FBBF24" font-size="11" font-weight="bold" font-family="sans-serif">LOW LIGHT</text>
    </svg>`,
  };
  return svgs[key] || svgs.healthy;
}

function renderSampleLeafCards() {
  const grid = document.getElementById("sampleLeafGrid");
  grid.innerHTML = Object.values(SAMPLE_LEAF_SCENARIOS)
    .map(
      (s) => `
      <button type="button" onclick="runSampleLeafTest('${s.id}')"
        class="ks-card-interactive p-3 rounded-xl border border-slate-200 bg-white text-left flex items-center gap-3 hover:bg-slate-50">
        ${getSampleLeafSvg(s.id)}
        <div class="min-w-0">
          <p class="font-bold text-xs sm:text-sm text-slate-900 leading-snug">${s.title}</p>
          <p class="text-[11px] text-slate-500 mt-0.5">${s.subtitle}</p>
        </div>
      </button>
    `
    )
    .join("");
}

async function runSampleLeafTest(sampleKey) {
  const container = document.getElementById("diseaseResultContainer");
  if (container) {
    container.innerHTML = `
      <div class="p-6 text-center space-y-3">
        <div class="w-12 h-12 mx-auto rounded-2xl bg-emerald-100 text-[#15803D] flex items-center justify-center text-2xl animate-pulse">🔬</div>
        <p class="text-sm font-bold text-slate-800">Scanning leaf photo with Dual-Model AI...</p>
        <div class="max-w-xs mx-auto h-2 rounded-full bg-slate-200 overflow-hidden">
          <div class="h-full w-2/3 bg-[#15803D] ocr-scan-bar rounded-full"></div>
        </div>
      </div>
    `;
  }
  const result = await detectDiseaseAPI({ sampleKey });
  state.completedSteps.add(4);
  renderLifecycleNavs();
  renderDiseaseResult(result);
}
window.runSampleLeafTest = runSampleLeafTest;

function renderDiseaseResult(res) {
  window._lastDiseaseResult = res;
  const container = document.getElementById("diseaseResultContainer");
  const pct = Math.round(res.confidence * 100);

  // CONFIDENCE THRESHOLD GATE (τ = 0.60)
  if (res.status === "uncertain" || !res.passedGate || res.confidence < CONFIDENCE_THRESHOLD) {
    const retakeText =
      state.lang === "hi"
        ? "अनिश्चित अनुमान (Confidence < 60%) — कृपया एक ही पत्ती की स्पष्ट और अच्छी रोशनी वाली फोटो दोबारा लें।"
        : res.message || "Uncertain, retake image — Confidence < 60%. Please capture a clear, well-lit photo of a single leaf.";

    container.innerHTML = `
      <div class="space-y-5">
        <div class="p-5 rounded-2xl bg-amber-50 border-2 border-[#D97706] space-y-3">
          <div class="flex items-start justify-between gap-2.5">
            <div class="flex items-center gap-2.5">
              <span class="w-9 h-9 rounded-xl bg-[#D97706] text-white flex items-center justify-center text-lg font-bold shrink-0">⚠️</span>
              <div>
                <p class="text-xs font-extrabold uppercase tracking-wider text-amber-800">Confidence Threshold Gate (τ = 0.60)</p>
                <p class="font-extrabold text-sm sm:text-base text-amber-950">${retakeText}</p>
              </div>
            </div>
            <button type="button" onclick="speakDiseaseResult()" class="px-2.5 py-1 rounded-lg bg-white border border-amber-300 text-amber-900 text-xs font-bold shrink-0 cursor-pointer">🔊 <span data-i18n="listenBtn">${uiText("listenBtn")}</span></button>
          </div>

          <div class="space-y-1.5 pt-2">
            <div class="flex justify-between text-xs font-bold text-amber-900">
              <span>Model Confidence Score</span>
              <span>${pct}% (Below 60% minimum)</span>
            </div>
            <div class="w-full h-3 rounded-full bg-amber-200 overflow-hidden">
              <div class="h-full bg-[#D97706] rounded-full" style="width: ${pct}%"></div>
            </div>
          </div>
        </div>

        <div class="p-4 rounded-xl bg-slate-50 border border-slate-200 text-xs sm:text-sm text-slate-700 space-y-1.5">
          <p class="font-bold text-slate-900">Tips for an accurate leaf scan:</p>
          <ul class="list-disc pl-4 space-y-1">
            <li>Hold camera 15–20 cm away from a single leaf in natural daylight.</li>
            <li>Place a plain light background or your palm behind the leaf for sharp focus.</li>
            <li>Avoid shadows, motion blur, or multiple overlapping leaves.</li>
          </ul>
        </div>
      </div>
    `;
    return;
  }

  const isHealthy = res.id === "healthy";
  const badgeStyle = isHealthy
    ? "bg-emerald-100 text-[#15803D] border-emerald-300"
    : "bg-rose-100 text-rose-800 border-rose-300";
  const barColor = isHealthy ? "bg-[#10B981]" : "bg-[#15803D]";

  container.innerHTML = `
    <div class="space-y-5">
      <div class="flex flex-wrap items-start justify-between gap-3 pb-4 border-b border-slate-100">
        <div>
          <span class="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-bold border ${badgeStyle} mb-2">
            ${isHealthy ? "✓ Healthy Foliage" : `⚠️ Severity: ${res.severity}`}
          </span>
          <h3 class="text-lg sm:text-xl font-extrabold text-slate-900">${res.detectedClass}</h3>
          <p class="text-xs text-slate-500 mt-0.5">Sample tested: ${res.title}</p>
        </div>
        <div class="text-right space-y-1">
          <div class="text-2xl font-extrabold text-[#15803D]">${pct}%</div>
          <div class="text-[11px] font-semibold text-slate-500">Confidence (≥ 60% Gate)</div>
          <button type="button" onclick="speakDiseaseResult()" class="px-2.5 py-1 rounded-lg bg-emerald-50 border border-emerald-200 hover:bg-emerald-100 text-[#15803D] text-xs font-bold cursor-pointer">🔊 <span data-i18n="listenBtn">${uiText("listenBtn")}</span></button>
        </div>
      </div>

      <!-- Probability Bar -->
      <div class="space-y-1">
        <div class="flex justify-between text-xs font-semibold text-slate-600">
          <span>Detection Probability</span>
          <span>${pct}%</span>
        </div>
        <div class="w-full h-3 rounded-full bg-slate-100 overflow-hidden">
          <div class="h-full ${barColor} rounded-full transition-all duration-300" style="width: ${pct}%"></div>
        </div>
      </div>

      <!-- Step-by-Step Organic & Chemical Treatment Advisory -->
      <div class="grid grid-cols-1 gap-3.5">
        <div class="p-4 rounded-xl bg-emerald-50 border border-emerald-200 space-y-2">
          <h4 class="font-bold text-sm text-[#15803D] flex items-center gap-1.5">
            <span>🌿</span> Step-by-Step Organic / IPM Advisory
          </h4>
          <ol class="list-decimal pl-4 space-y-1 text-xs sm:text-sm text-slate-700">
            ${res.organicAdvisory.map((step) => `<li>${step}</li>`).join("")}
          </ol>
        </div>

        <div class="p-4 rounded-xl bg-slate-50 border border-slate-200 space-y-2">
          <h4 class="font-bold text-sm text-slate-800 flex items-center gap-1.5">
            <span>🧪</span> Chemical Control Advisory (If Threshold Exceeded)
          </h4>
          <ol class="list-decimal pl-4 space-y-1 text-xs sm:text-sm text-slate-700">
            ${res.chemicalAdvisory.map((step) => `<li>${step}</li>`).join("")}
          </ol>
        </div>
      </div>
    </div>
  `;
}

/* ==========================================================================
   12. TAB 5: YIELD & HARVEST PREDICTION
   ========================================================================== */
function renderTab5Yield() {
  const noCropAlert = document.getElementById("tab5NoCropAlert");
  const container = document.getElementById("yieldPredictionContent");

  if (!state.selectedCrop || !state.yieldPrediction) {
    noCropAlert.classList.remove("hidden");
    container.innerHTML = "";
    return;
  }

  noCropAlert.classList.add("hidden");
  const y = state.yieldPrediction;
  const sp = state.soilProfile;

  container.innerHTML = `
    <div class="grid grid-cols-1 sm:grid-cols-3 gap-4">
      <div class="ks-card p-6 border-l-4 border-l-[#15803D]">
        <div class="flex items-center justify-between gap-2">
          <div class="text-xs font-semibold text-slate-500">🌾 ${uiText("lblPredYield")}</div>
          <button type="button" onclick="speakSection('tab5_yield')" class="px-2 py-0.5 rounded-lg bg-emerald-50 hover:bg-emerald-100 border border-emerald-200 text-[#15803D] text-[11px] font-bold cursor-pointer">🔊 <span data-i18n="listenShortBtn">${uiText("listenShortBtn")}</span></button>
        </div>
        <div class="text-3xl font-extrabold text-[#15803D] mt-1">${y.totalYieldQtl} qtl</div>
        <div class="text-xs text-slate-500 mt-1">${y.yieldPerHa} qtl/ha × ${sp.plotArea} ha • ${y.qualityGrade}</div>
      </div>

      <div class="ks-card p-6 border-l-4 border-l-[#D97706]">
        <div class="flex items-center justify-between gap-2">
          <div class="text-xs font-semibold text-slate-500">📅 ${uiText("lblHarvWindow")}</div>
          <button type="button" onclick="speakSection('tab5_window')" class="px-2 py-0.5 rounded-lg bg-amber-50 hover:bg-amber-100 border border-amber-200 text-[#B45309] text-[11px] font-bold cursor-pointer">🔊 <span data-i18n="listenShortBtn">${uiText("listenShortBtn")}</span></button>
        </div>
        <div class="text-2xl font-extrabold text-slate-900 mt-1">${y.harvestWindow}</div>
        <div class="text-xs text-slate-500 mt-1">${sp.district} • ${sp.season}</div>
      </div>

      <div class="ks-card p-6 border-l-4 border-l-[#15803D] bg-emerald-50/40">
        <div class="flex items-center justify-between gap-2">
          <div class="text-xs font-semibold text-slate-600">💰 ${uiText("lblNetProfit")}</div>
          <button type="button" onclick="speakSection('tab5_profit')" class="px-2 py-0.5 rounded-lg bg-white hover:bg-emerald-100 border border-emerald-200 text-[#15803D] text-[11px] font-bold cursor-pointer">🔊 <span data-i18n="listenShortBtn">${uiText("listenShortBtn")}</span></button>
        </div>
        <div class="text-3xl font-extrabold text-[#15803D] mt-1">₹${y.projectedNetProfit.toLocaleString("en-IN")}</div>
        <div class="text-xs text-slate-600 mt-1">Sale ₹${y.projectedRevenue.toLocaleString("en-IN")} − Cost ₹${y.totalCost.toLocaleString("en-IN")}</div>
      </div>
    </div>

    <div class="ks-card p-6 flex flex-col sm:flex-row sm:items-center justify-between gap-4 bg-emerald-50 border border-emerald-200">
      <div>
        <div class="flex items-center gap-2">
          <p class="text-xs font-bold uppercase tracking-wide text-[#15803D]">${uiText("lblCheckMandiTitle")}</p>
          <button type="button" onclick="speakSection('tab5_mandi_cta')" class="px-2 py-0.5 rounded-lg bg-white hover:bg-emerald-100 border border-emerald-200 text-[#15803D] text-[11px] font-bold cursor-pointer">🔊 <span data-i18n="listenShortBtn">${uiText("listenShortBtn")}</span></button>
        </div>
        <p class="text-sm text-slate-700 mt-1">
          See today's mandi rate for <strong>${state.selectedCrop.shortName}</strong> across nearby Madhya Pradesh mandis.
        </p>
      </div>
      <button type="button" onclick="viewLiveMandiPrices()"
        class="btn-touch px-6 py-3.5 rounded-xl bg-[#15803D] hover:bg-[#166534] text-white font-bold text-sm sm:text-base shadow-sm shrink-0">
        ${uiText("lblCheckMandiBtn")}
      </button>
    </div>
  `;
}

function viewLiveMandiPrices() {
  state.completedSteps.add(5);
  state.compareCommodityKey = state.selectedCrop ? state.selectedCrop.id : "soybean";
  if (MP_MANDI_DIRECTORY[state.soilProfile.district]) {
    state.bhavMandiKey = state.soilProfile.district;
  }
  switchTab(6);
}
window.viewLiveMandiPrices = viewLiveMandiPrices;

/* ==========================================================================
   13. TAB 6: e-MANDI CROP PRICES (KHETIWADI-STYLE MP MANDI BHAV)
   ========================================================================== */
function initTab6MarketplaceListeners() {
  const searchInput = document.getElementById("mandiCropSearchInput");
  if (searchInput) {
    searchInput.addEventListener("input", (e) => {
      state.bhavSearchQuery = e.target.value.trim().toLowerCase();
      renderMpBhavTable();
    });
  }
}

function renderTab6Mandi() {
  // Only 3 e-Mandi Bhav features:
  // 1) Mandi-wise Crop Prices (Directory + Search/Filter + Daily Bhav Table)
  // 2) Multi-Mandi Price Comparison (भाव तुलना)
  // 3) 7-Day Market Trend Graph (तेजी-मंदी ग्राफ)
  renderMpMandiDirectoryControls();
  renderMpBhavTable();
  renderMandiComparisonAndTrend();
}

async function loadAndRenderAdminOverview() {
  const metricsEl = document.getElementById("adminMetricsGrid");
  const logsEl = document.getElementById("adminLogsContainer");
  try {
    const data = await getAdminOverviewAPI();
    const m = data.metrics;
    metricsEl.innerHTML = [
      ["Users", m.total_users],
      ["Profiles", m.total_profiles],
      ["Predictions", m.total_predictions],
      ["Leaf Scans", m.total_diseases ?? 0],
      ["Quarantined", m.total_quarantined],
      ["Feedback", m.total_feedback],
    ]
      .map(
        ([label, val]) => `
      <div class="p-3 rounded-xl bg-slate-50 border border-slate-200">
        <div class="text-[11px] text-slate-500 font-semibold">${label}</div>
        <div class="text-xl font-extrabold text-[#15803D]">${val}</div>
      </div>
    `
      )
      .join("");

    logsEl.innerHTML = `
      <div>
        <h4 class="font-bold text-sm text-slate-800 mb-2">Recent Quarantine Logs (${data.quarantine_logs.length})</h4>
        <div class="max-h-40 overflow-y-auto border border-slate-200 rounded-xl divide-y divide-slate-100 text-xs">
          ${data.quarantine_logs.map((q) => `<div class="p-2.5 flex justify-between gap-2"><span><strong>${q.error_code}</strong> (${q.request_id || "-"}): ${q.reason}</span><span class="text-slate-400 shrink-0">${q.created_at}</span></div>`).join("") || '<div class="p-3 text-slate-500">No quarantine events logged yet.</div>'}
        </div>
      </div>
      <div>
        <h4 class="font-bold text-sm text-slate-800 mb-2">Recent ML Prediction Logs (${data.prediction_logs.length})</h4>
        <div class="max-h-40 overflow-y-auto border border-slate-200 rounded-xl divide-y divide-slate-100 text-xs">
          ${data.prediction_logs.map((p) => `<div class="p-2.5 flex justify-between gap-2"><span><strong>${p.model_type}</strong> → ${p.prediction} (${Math.round(p.confidence * 100)}%, ${p.latency_ms} ms)</span><span class="text-slate-400 shrink-0">${p.created_at}</span></div>`).join("") || '<div class="p-3 text-slate-500">No predictions logged yet.</div>'}
        </div>
      </div>
    `;
  } catch (err) {
    logsEl.innerHTML = `<p class="text-xs text-rose-600">Failed to load admin overview: ${err.message}</p>`;
  }
}

function renderMpMandiDirectoryControls() {
  const activeMandi = MP_MANDI_DIRECTORY[state.bhavMandiKey] || MP_MANDI_DIRECTORY.Indore;
  const activeLabel = document.getElementById("activeBhavMandiLabel");
  if (activeLabel) activeLabel.textContent = `${activeMandi.name} • ${activeMandi.yard}`;

  const dateBadge = document.getElementById("mandiLiveDateBadge");
  if (dateBadge) {
    const todayStr = new Date().toLocaleDateString("en-IN", { day: "2-digit", month: "short", year: "numeric" });
    dateBadge.textContent = `MP Mandi Bhav • ${todayStr}`;
  }

  const pillsContainer = document.getElementById("mandiPillsContainer");
  if (pillsContainer) {
    pillsContainer.innerHTML = Object.values(MP_MANDI_DIRECTORY)
      .map((m) => {
        const active = m.key === state.bhavMandiKey;
        return `
          <button type="button" onclick="selectBhavMandi('${m.key}')"
            class="btn-touch min-h-[38px] px-3.5 py-1.5 rounded-xl text-xs font-bold border transition-colors ${
              active
                ? "bg-[#15803D] text-white border-[#15803D] shadow-sm"
                : "bg-slate-50 text-slate-700 border-slate-200 hover:bg-emerald-50 hover:border-emerald-300"
            }">
            ${m.name}
          </button>
        `;
      })
      .join("");
  }

  const chipsContainer = document.getElementById("commodityFilterChips");
  if (chipsContainer) {
    const chips = [
      { key: "all", label: "All / सभी" },
      ...MP_BHAV_COMMODITIES.map((c) => ({ key: c.key, label: `${c.icon} ${c.hindi}` })),
    ];
    chipsContainer.innerHTML = chips
      .map((ch) => {
        const active = ch.key === state.bhavCropFilter;
        return `
          <button type="button" onclick="setBhavCropFilter('${ch.key}')"
            class="px-3 py-1.5 rounded-full text-xs font-semibold whitespace-nowrap border shrink-0 transition-colors ${
              active
                ? "bg-emerald-100 text-[#15803D] border-emerald-400 font-bold"
                : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
            }">
            ${ch.label}
          </button>
        `;
      })
      .join("");
  }
}

function renderMpBhavTable() {
  const tbody = document.getElementById("mpBhavTableBody");
  if (!tbody) return;

  const q = state.bhavSearchQuery;
  const baseList = [...MP_BHAV_COMMODITIES];
  if (state.selectedCrop && !baseList.some((c) => c.key === state.selectedCrop.id)) {
    baseList.unshift(resolveCommodityForComparison(state.selectedCrop.id));
  }
  const rows = baseList
    .filter((c) => (state.bhavCropFilter === "all" ? true : c.key === state.bhavCropFilter))
    .map((c) => getMandiRowForCommodity(state.bhavMandiKey, c))
    .filter((r) => {
      if (!q) return true;
      return (
        r.label.toLowerCase().includes(q) ||
        r.hindi.toLowerCase().includes(q) ||
        r.variety.toLowerCase().includes(q)
      );
    });

  if (rows.length === 0) {
    tbody.innerHTML = `
      <tr>
        <td colspan="7" class="py-8 px-4 text-center text-sm text-slate-500">
          No crop matched "${state.bhavSearchQuery}". Clear the search box or select "All / सभी".
        </td>
      </tr>
    `;
    return;
  }

  tbody.innerHTML = rows
    .map((r) => {
      const isComparing = r.key === state.compareCommodityKey;
      const isFarmerCrop = state.selectedCrop && state.selectedCrop.id === r.key;
      const trendUp = r.trend >= 0;

      return `
        <tr onclick="selectCompareCommodity('${r.key}')"
          class="cursor-pointer transition-colors ${
            isComparing ? "bg-emerald-50/70" : "hover:bg-slate-50"
          }">
          <td class="py-3.5 px-4">
            <div class="flex items-center gap-2.5">
              <span class="text-xl">${r.icon}</span>
              <div>
                <div class="font-bold text-slate-900 flex items-center gap-1.5">
                  <span>${r.hindi} (${r.label})</span>
                  ${isFarmerCrop ? '<span class="px-1.5 py-0.5 rounded bg-[#15803D] text-white text-[10px] font-bold">Your Crop</span>' : ""}
                </div>
                <div class="text-[11px] text-slate-500">${r.variety}</div>
              </div>
            </div>
          </td>
          <td class="py-3.5 px-3 text-right font-semibold text-slate-700">₹${r.min.toLocaleString("en-IN")}</td>
          <td class="py-3.5 px-3 text-right font-semibold text-slate-700">₹${r.max.toLocaleString("en-IN")}</td>
          <td class="py-3.5 px-3 text-right">
            <span class="px-2.5 py-1 rounded-lg bg-emerald-50 border border-emerald-200 font-extrabold text-[#15803D]">
              ₹${r.modal.toLocaleString("en-IN")}
            </span>
          </td>
          <td class="py-3.5 px-3 text-right text-slate-600 font-medium">${r.arrivalBags.toLocaleString("en-IN")} बोरी</td>
          <td class="py-3.5 px-3 text-center">
            <span class="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-xs font-bold ${
              trendUp ? "bg-emerald-100 text-[#15803D]" : "bg-amber-100 text-[#D97706]"
            }">
              ${trendUp ? "▲" : "▼"} ₹${Math.abs(r.trend)}
            </span>
          </td>
          <td class="py-3.5 px-4 text-right">
            <button type="button" onclick="event.stopPropagation(); selectCompareCommodity('${r.key}')"
              class="px-3 py-1.5 rounded-lg text-xs font-bold border ${
                isComparing
                  ? "bg-[#15803D] text-white border-[#15803D]"
                  : "bg-white text-[#15803D] border-emerald-300 hover:bg-emerald-50"
              }">
              ${isComparing ? "Viewing ✓" : "तुलना करें"}
            </button>
          </td>
        </tr>
      `;
    })
    .join("");
}

function resolveCommodityForComparison(cropKey) {
  const staticFound = MP_BHAV_COMMODITIES.find((c) => c.key === cropKey);
  if (staticFound) return staticFound;

  if (state.selectedCrop && state.selectedCrop.id === cropKey) {
    const baseModal = (state.mandiData && Number(state.mandiData.modalPrice)) || state.selectedCrop.basePricePerQtl || 3200;
    const baseMin = (state.mandiData && Number(state.mandiData.minPrice)) || Math.round(baseModal * 0.86);
    const baseMax = (state.mandiData && Number(state.mandiData.maxPrice)) || Math.round(baseModal * 1.12);
    return {
      key: state.selectedCrop.id,
      label: state.selectedCrop.shortName || state.selectedCrop.name,
      hindi: state.selectedCrop.hindiName || state.selectedCrop.shortName,
      variety: state.selectedCrop.name || "MP Grade A FAQ",
      icon: "🌾",
      baseMin,
      baseModal,
      baseMax,
      arrivalBags: 4200,
      trend: 45,
      history: [-140, -110, -85, -55, -35, -15, 0].map((d) => Math.max(400, baseModal + d)),
    };
  }
  return MP_BHAV_COMMODITIES[0];
}

function renderMandiComparisonAndTrend() {
  const commodity = resolveCommodityForComparison(state.compareCommodityKey);

  // 1. भाव तुलना (Compare across all 8 MP Mandis)
  const comparisons = Object.keys(MP_MANDI_DIRECTORY).map((mKey) => ({
    mandi: MP_MANDI_DIRECTORY[mKey],
    row: getMandiRowForCommodity(mKey, commodity),
  }));
  comparisons.sort((a, b) => b.row.modal - a.row.modal);
  const topModal = comparisons[0].row.modal;
  const minModal = comparisons[comparisons.length - 1].row.modal;

  const compareCard = document.getElementById("mandiCompareCard");
  if (compareCard) {
    compareCard.innerHTML = `
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div>
          <span class="text-[11px] font-bold uppercase tracking-wider text-[#15803D]">भाव तुलना • Multi-Mandi Price Comparison</span>
          <h3 class="text-base sm:text-lg font-extrabold text-slate-900 mt-0.5">
            ${commodity.icon} ${commodity.hindi} (${commodity.label}) — Across MP Mandis
          </h3>
        </div>
        <div class="flex items-center gap-2">
          <span class="px-2.5 py-1 rounded-full bg-amber-50 border border-amber-200 text-xs font-bold text-[#D97706]">
            Spread: ₹${(topModal - minModal).toLocaleString("en-IN")}/qtl
          </span>
          <button type="button" onclick="speakSection('tab6_compare')" class="px-2.5 py-1 rounded-lg bg-emerald-50 hover:bg-emerald-100 border border-emerald-200 text-[#15803D] text-xs font-bold cursor-pointer">
            🔊 <span data-i18n="listenShortBtn">${uiText("listenShortBtn")}</span>
          </button>
        </div>
      </div>

      <div class="space-y-2.5">
        ${comparisons
          .map((item, idx) => {
            const pct = Math.max(40, Math.round((item.row.modal / topModal) * 100));
            const isSelectedMandi = item.mandi.key === state.bhavMandiKey;
            return `
              <div class="space-y-1 p-2 rounded-xl ${isSelectedMandi ? "bg-emerald-50/70 border border-emerald-200" : ""}">
                <div class="flex items-center justify-between text-xs">
                  <span class="font-bold text-slate-800 flex items-center gap-1.5">
                    <span>${item.mandi.name}</span>
                    ${idx === 0 ? '<span class="px-1.5 py-0.5 rounded bg-[#15803D] text-white text-[10px]">🏆 Highest</span>' : ""}
                    ${isSelectedMandi ? '<span class="px-1.5 py-0.5 rounded bg-emerald-200 text-[#15803D] text-[10px]">Active</span>' : ""}
                  </span>
                  <span class="font-extrabold text-[#15803D]">₹${item.row.modal.toLocaleString("en-IN")}/qtl</span>
                </div>
                <div class="w-full h-2 rounded-full bg-slate-100 overflow-hidden">
                  <div class="h-full rounded-full ${idx === 0 ? "bg-[#15803D]" : "bg-[#10B981]/80"}" style="width: ${pct}%"></div>
                </div>
              </div>
            `;
          })
          .join("")}
      </div>
    `;
  }

  // 2. 7-Day Price Trend Chart (SVG)
  const activeRow = getMandiRowForCommodity(state.bhavMandiKey, commodity);
  const activeMandi = MP_MANDI_DIRECTORY[state.bhavMandiKey] || MP_MANDI_DIRECTORY.Indore;
  const vals = activeRow.history;
  const minV = Math.min(...vals) - 60;
  const maxV = Math.max(...vals) + 60;
  const span = Math.max(1, maxV - minV);
  const w = 360;
  const h = 150;
  const padX = 22;
  const padY = 18;
  const stepX = (w - padX * 2) / (vals.length - 1);

  const points = vals.map((v, i) => {
    const x = padX + i * stepX;
    const y = h - padY - ((v - minV) / span) * (h - padY * 2);
    return { x: +x.toFixed(1), y: +y.toFixed(1), val: v };
  });

  const polylinePoints = points.map((p) => `${p.x},${p.y}`).join(" ");
  const areaPoints = `${points[0].x},${h - padY} ${polylinePoints} ${points[points.length - 1].x},${h - padY}`;
  const net7d = vals[vals.length - 1] - vals[0];
  const dayLabels = ["D-6", "D-5", "D-4", "D-3", "D-2", "Yest", "Today"];

  const trendCard = document.getElementById("mandiTrendChartCard");
  if (trendCard) {
    trendCard.innerHTML = `
      <div class="flex items-start justify-between gap-2">
        <div>
          <span class="text-[11px] font-bold uppercase tracking-wider text-[#15803D]">7-Day Market Trend • तेजी-मंदी ग्राफ</span>
          <h3 class="text-base font-extrabold text-slate-900 mt-0.5">${commodity.hindi} @ ${activeMandi.key}</h3>
        </div>
        <div class="flex items-center gap-2">
          <span class="px-2.5 py-1 rounded-full text-xs font-bold ${
            net7d >= 0 ? "bg-emerald-100 text-[#15803D]" : "bg-amber-100 text-[#D97706]"
          }">
            7d: ${net7d >= 0 ? "+" : ""}₹${net7d}/qtl
          </span>
          <button type="button" onclick="speakSection('tab6_trend')" class="px-2.5 py-1 rounded-lg bg-emerald-50 hover:bg-emerald-100 border border-emerald-200 text-[#15803D] text-xs font-bold cursor-pointer">
            🔊 <span data-i18n="listenShortBtn">${uiText("listenShortBtn")}</span>
          </button>
        </div>
      </div>

      <div class="rounded-xl bg-slate-50 border border-slate-200 p-3">
        <svg viewBox="0 0 ${w} ${h + 18}" class="w-full h-44 overflow-visible">
          <defs>
            <linearGradient id="bhavAreaGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#10B981" stop-opacity="0.32"/>
              <stop offset="100%" stop-color="#10B981" stop-opacity="0.02"/>
            </linearGradient>
          </defs>
          <polygon points="${areaPoints}" fill="url(#bhavAreaGrad)" />
          <polyline points="${polylinePoints}" fill="none" stroke="#15803D" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" />
          ${points
            .map(
              (p, i) => `
            <circle cx="${p.x}" cy="${p.y}" r="${i === points.length - 1 ? 5 : 3.5}" fill="${i === points.length - 1 ? "#15803D" : "#10B981"}" stroke="#FFFFFF" stroke-width="1.5" />
            <text x="${p.x}" y="${h + 8}" text-anchor="middle" fill="#64748B" font-size="10" font-family="sans-serif">${dayLabels[i]}</text>
          `
            )
            .join("")}
        </svg>
      </div>

      <div class="grid grid-cols-3 gap-2 text-center text-xs">
        <div class="p-2.5 rounded-xl bg-slate-50 border border-slate-200">
          <div class="text-slate-500">7d Low</div>
          <div class="font-bold text-slate-800">₹${Math.min(...vals).toLocaleString("en-IN")}</div>
        </div>
        <div class="p-2.5 rounded-xl bg-emerald-50 border border-emerald-200">
          <div class="text-[#15803D] font-semibold">Today Modal</div>
          <div class="font-extrabold text-[#15803D]">₹${vals[vals.length - 1].toLocaleString("en-IN")}</div>
        </div>
        <div class="p-2.5 rounded-xl bg-slate-50 border border-slate-200">
          <div class="text-slate-500">7d High</div>
          <div class="font-bold text-slate-800">₹${Math.max(...vals).toLocaleString("en-IN")}</div>
        </div>
      </div>
    `;
  }
}

function selectBhavMandi(mandiKey) {
  state.bhavMandiKey = mandiKey;
  renderMpMandiDirectoryControls();
  renderMpBhavTable();
  renderMandiComparisonAndTrend();
}
window.selectBhavMandi = selectBhavMandi;

function setBhavCropFilter(filterKey) {
  state.bhavCropFilter = filterKey;
  if (filterKey !== "all") {
    state.compareCommodityKey = filterKey;
    renderMandiComparisonAndTrend();
  }
  renderMpMandiDirectoryControls();
  renderMpBhavTable();
}
window.setBhavCropFilter = setBhavCropFilter;

function selectCompareCommodity(cropKey) {
  state.compareCommodityKey = cropKey;
  renderMpBhavTable();
  renderMandiComparisonAndTrend();
}
window.selectCompareCommodity = selectCompareCommodity;

/* ==========================================================================
   14. TOAST UTILITY
   ========================================================================== */
function showToast(message, type = "info") {
  const container = document.getElementById("toastContainer");
  const colors = {
    success: "bg-[#15803D] text-white border-emerald-700",
    error: "bg-rose-600 text-white border-rose-700",
    info: "bg-slate-900 text-white border-slate-700",
  };
  const toast = document.createElement("div");
  toast.className = `pointer-events-auto px-4 py-3 rounded-xl border shadow-lg text-xs sm:text-sm font-semibold flex items-center justify-between gap-3 ${colors[type] || colors.info}`;
  toast.innerHTML = `<span>${message}</span>`;
  container.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = "0";
    toast.style.transition = "opacity 0.25s ease";
    setTimeout(() => toast.remove(), 250);
  }, 3400);
}

/* ==========================================================================
   15. MULTI-MODEL ENGINE SELECTOR & BENCHMARK LEADERBOARD
   ========================================================================== */
function initMultiModelControls() {
  const modelSelect = document.getElementById("cropModelSelect");
  const toggleBtn = document.getElementById("toggleLeaderboardBtn");
  const lbCard = document.getElementById("modelLeaderboardCard");
  const lbTable = document.getElementById("modelLeaderboardTable");
  const lbSummary = document.getElementById("benchmarkDatasetSummary");

  if (modelSelect) {
    modelSelect.addEventListener("change", async () => {
      state.selectedModel = normalizeModelChoice(modelSelect.value);
      modelSelect.disabled = true;
      try {
        const recRes = await recommendCropAPI({
          ...state.soilProfile,
          input_mode: state.soilProfile.isEstimated ? "no_card" : "manual",
        });
        if (recRes.profile_id) state.profileId = recRes.profile_id;
        state.recommendations = recRes.recommendations || state.recommendations;
        state.expandedRecommendations = recRes.expandedRecommendations || recRes.recommendations || state.expandedRecommendations;
        state.globalTop3 = recRes.globalTop3 || [];
        saveSessionToStorage();
        renderCropRecommendations();
        showToast(`Switched AI engine to ${modelSelect.options[modelSelect.selectedIndex].text}`, "success");
      } catch (err) {
        showToast("Could not re-run model inference: " + (err.message || "Error"), "error");
      } finally {
        modelSelect.disabled = false;
      }
    });
  }

  document.querySelectorAll(".tab2-cat-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      setTab2Category(btn.dataset.category || "All");
    });
  });

  const sortSel = document.getElementById("tab2SortSelect");
  if (sortSel) {
    sortSel.addEventListener("change", () => {
      state.tab2Sort = sortSel.value || "confidence";
      renderCropRecommendations();
    });
  }

  if (toggleBtn && lbCard && lbTable) {
    toggleBtn.addEventListener("click", async () => {
      const isHidden = lbCard.classList.contains("hidden");
      if (!isHidden) {
        lbCard.classList.add("hidden");
        return;
      }
      lbCard.classList.remove("hidden");
      lbTable.innerHTML = `<p class="text-xs text-slate-500 py-2">Loading model accuracy comparison...</p>`;
      try {
        const data = await apiRequest("/models/benchmark", { method: "GET" }, () => ({
          datasets: { mp_regional: { rows: 3150, crops: 8 }, global_kaggle: { rows: 2200, crops: 22 }, unified_total: { rows: 5350, crops: 25 } },
          mp_regional_benchmark: [],
          unified_global_benchmark: [],
        }));
        const ds = data.datasets || {};
        if (lbSummary && ds.unified_total) {
          lbSummary.textContent = `MP Regional (${ds.mp_regional?.rows || 3150} rows) + Global Soil Dataset (${ds.global_kaggle?.rows || 2200} rows) = ${ds.unified_total.rows} verified samples (${ds.unified_total.crops} crops).`;
        }
        const allRows = (data.unified_global_benchmark && data.unified_global_benchmark.length > 0)
          ? data.unified_global_benchmark
          : (data.mp_regional_benchmark || []);
        const coreKeys = new Set(["random_forest", "ensemble", "xgboost", "decision_tree"]);
        const filteredRows = allRows.filter((r) => coreKeys.has(r.key));
        const rows = (filteredRows.length > 0 ? filteredRows : allRows.slice(0, 4)).map((r) => ({
          ...r,
          displayName: r.key === "ensemble" ? "Hybrid Crop Engine (RF + Boosting)" : r.name,
        }));
        lbTable.innerHTML = `
          <table class="min-w-full text-xs border border-slate-200 rounded-xl overflow-hidden">
            <thead class="bg-slate-900 text-white">
              <tr>
                <th class="px-3 py-2 text-left">Rank</th>
                <th class="px-3 py-2 text-left">Algorithm / Model</th>
                <th class="px-3 py-2 text-right">Accuracy</th>
                <th class="px-3 py-2 text-right">Macro F1</th>
                <th class="px-3 py-2 text-right">Precision</th>
                <th class="px-3 py-2 text-right">Latency/Sample</th>
              </tr>
            </thead>
            <tbody class="divide-y divide-slate-100">
              ${rows.map((r, i) => `
                <tr class="${i === 0 ? "bg-emerald-50 font-bold" : "bg-white"}">
                  <td class="px-3 py-2">#${i + 1}</td>
                  <td class="px-3 py-2">${r.displayName || r.name}</td>
                  <td class="px-3 py-2 text-right text-[#15803D] font-bold">${r.accuracy}%</td>
                  <td class="px-3 py-2 text-right">${r.macro_f1}%</td>
                  <td class="px-3 py-2 text-right">${r.precision}%</td>
                  <td class="px-3 py-2 text-right">${r.latency_ms_per_sample} ms</td>
                </tr>
              `).join("")}
            </tbody>
          </table>
        `;
      } catch (err) {
        lbTable.innerHTML = `<p class="text-xs text-rose-600 py-2">Failed to load benchmark.</p>`;
      }
    });
  }
}

const MP_ALL_DISTRICTS = [
  ["Indore", "Malwa Plateau"], ["Ujjain", "Malwa Plateau"], ["Dewas", "Malwa Plateau"],
  ["Dhar", "Malwa Plateau"], ["Ratlam", "Malwa Plateau"], ["Mandsaur", "Malwa Plateau"],
  ["Neemuch", "Malwa Plateau"], ["Shajapur", "Malwa Plateau"], ["Agar Malwa", "Malwa Plateau"],
  ["Rajgarh", "Malwa Plateau"],
  ["Bhopal", "Vindhya Plateau"], ["Sehore", "Vindhya Plateau"], ["Raisen", "Vindhya Plateau"],
  ["Vidisha", "Vindhya Plateau"], ["Sagar", "Vindhya Plateau"], ["Damoh", "Vindhya Plateau"],
  ["Guna", "Gird / Chambal"], ["Ashoknagar", "Gird / Chambal"], ["Shivpuri", "Gird / Chambal"],
  ["Gwalior", "Gird / Chambal"], ["Datia", "Gird / Chambal"], ["Morena", "Gird / Chambal"],
  ["Bhind", "Gird / Chambal"], ["Sheopur", "Gird / Chambal"],
  ["Khargone", "Nimar & Narmada Valley"], ["Khandwa", "Nimar & Narmada Valley"], ["Burhanpur", "Nimar & Narmada Valley"],
  ["Barwani", "Nimar & Narmada Valley"], ["Alirajpur", "Nimar & Narmada Valley"], ["Jhabua", "Nimar & Narmada Valley"],
  ["Harda", "Nimar & Narmada Valley"], ["Narmadapuram", "Nimar & Narmada Valley"], ["Betul", "Nimar & Narmada Valley"],
  ["Jabalpur", "Mahakoshal / Kymore"], ["Katni", "Mahakoshal / Kymore"], ["Narsinghpur", "Mahakoshal / Kymore"],
  ["Chhindwara", "Mahakoshal / Kymore"], ["Pandhurna", "Mahakoshal / Kymore"], ["Seoni", "Mahakoshal / Kymore"],
  ["Mandla", "Mahakoshal / Kymore"], ["Dindori", "Mahakoshal / Kymore"], ["Balaghat", "Mahakoshal / Kymore"],
  ["Chhatarpur", "Bundelkhand"], ["Tikamgarh", "Bundelkhand"], ["Niwari", "Bundelkhand"], ["Panna", "Bundelkhand"],
  ["Rewa", "Baghelkhand"], ["Mauganj", "Baghelkhand"], ["Satna", "Baghelkhand"],
  ["Maihar", "Baghelkhand"], ["Sidhi", "Baghelkhand"], ["Singrauli", "Baghelkhand"],
  ["Shahdol", "Baghelkhand"], ["Umaria", "Baghelkhand"], ["Anuppur", "Baghelkhand"],
];

function populateAllMpDistricts() {
  ["regDistrictInput", "districtSelect"].forEach((id) => {
    const sel = document.getElementById(id);
    if (!sel) return;
    const prev = sel.value || "Indore";
    sel.innerHTML = MP_ALL_DISTRICTS
      .map(([d, z]) => `<option value="${d}">${d} (${z})</option>`)
      .join("");
    if (MP_ALL_DISTRICTS.some(([d]) => d === prev)) {
      sel.value = prev;
    }
  });
}

function renderWeatherObject(w) {
  if (!w || !w.current) return;
  const hdrIcon = document.getElementById("headerWeatherIcon");
  const hdrText = document.getElementById("headerWeatherText");
  if (hdrIcon && hdrText) {
    hdrIcon.textContent = w.current.icon || "🌤️";
    hdrText.textContent = `${w.district}: ${w.current.tempC}°C • ${w.current.humidity}% RH`;
  }

  const titleEl = document.getElementById("weatherTitle");
  const mainIcon = document.getElementById("weatherMainIcon");
  const metaLine = document.getElementById("weatherMetaLine");
  const bodyEl = document.getElementById("liveWeatherBody");
  if (titleEl && bodyEl) {
    mainIcon.textContent = w.current.icon || "🌤️";
    titleEl.textContent = `${w.district} (${w.region})`;
    metaLine.textContent = `${w.source} • ${w.updatedAt}`;

    const sprayCls = w.sprayAdvisory && w.sprayAdvisory.level === "warning"
      ? "bg-amber-50 border-amber-200 text-amber-900"
      : "bg-emerald-50 border-emerald-200 text-[#15803D]";

    const forecastHtml = (w.forecast || []).map((d) => `
      <div class="p-2.5 rounded-xl bg-slate-50 border border-slate-200 text-center text-xs">
        <div class="font-bold text-slate-700">${d.date.slice(5)}</div>
        <div class="text-xl my-1">${d.icon}</div>
        <div class="font-extrabold text-slate-900">${d.tempMax}° / ${d.tempMin}°</div>
        <div class="text-[11px] text-slate-500">💧 ${d.rainMm} mm</div>
      </div>
    `).join("");

    bodyEl.innerHTML = `
      <div class="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs">
        <div class="p-3 rounded-xl bg-sky-50 border border-sky-200">
          <div class="text-slate-600">${uiText("lblTemp")}</div>
          <div class="text-lg font-extrabold text-sky-900">${w.current.tempC}°C</div>
          <div class="text-[11px] text-sky-700">${w.current.condition}</div>
        </div>
        <div class="p-3 rounded-xl bg-slate-50 border border-slate-200">
          <div class="text-slate-600">${uiText("lblHumid")}</div>
          <div class="text-lg font-extrabold text-slate-900">${w.current.humidity}%</div>
        </div>
        <div class="p-3 rounded-xl bg-slate-50 border border-slate-200">
          <div class="text-slate-600">${uiText("lblWind")}</div>
          <div class="text-lg font-extrabold text-slate-900">${w.current.windKmh} km/h</div>
        </div>
        <div class="p-3 rounded-xl bg-slate-50 border border-slate-200">
          <div class="text-slate-600">${uiText("lblRain")}</div>
          <div class="text-lg font-extrabold text-slate-900">${w.current.rainMm} mm</div>
        </div>
      </div>
      <div class="p-3 rounded-xl border text-xs ${sprayCls}">
        <strong>🌾 ${uiText("lblSprayTitle")} ${w.sprayAdvisory.status}</strong> — ${w.sprayAdvisory.reason}
      </div>
      ${forecastHtml ? `<div class="grid grid-cols-2 sm:grid-cols-5 gap-2">${forecastHtml}</div>` : ""}
    `;
  }
}

async function loadAndRenderLiveWeather(forceToast = false) {
  const district = (state.soilProfile && state.soilProfile.district) || (state.user && state.user.district) || "Indore";
  try {
    const w = await apiRequest(`/weather/${encodeURIComponent(district)}`, { method: "GET" }, () => ({
      district,
      region: "Malwa Plateau",
      source: "MP Regional Baseline",
      isLive: false,
      updatedAt: "Offline",
      current: { tempC: 25.0, humidity: 50, windKmh: 9.0, rainMm: 0, condition: "Clear Sky", icon: "☀️" },
      sprayAdvisory: { status: "Suitable for Spraying", reason: "Low wind & dry canopy.", level: "good" },
      forecast: [],
    }));
    state._lastWeather = w;
    renderWeatherObject(w);
    if (forceToast) {
      showToast(`Weather updated for ${w.district} (${w.current.tempC}°C)`, "success");
    }
  } catch (err) {
    if (forceToast) {
      showToast("Weather update failed: " + (err.message || "Error"), "error");
    }
  }
}
