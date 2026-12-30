
/* ==================================================
   1. CONFIGURATION
================================================== */

const API_URL = "http://127.0.0.1:8000/predict";

const HISTORY_STORAGE_KEY = "cybershield_scan_history";

const MAX_HISTORY_ITEMS = 10;


/* ==================================================
   2. DOM ELEMENTS
================================================== */

const urlInput = document.getElementById("urlInput");

const scanButton = document.getElementById("scanButton");

const errorMessage = document.getElementById("errorMessage");

const loadingIndicator = document.getElementById("loadingIndicator");

const resultSection = document.getElementById("resultSection");

const resultTitle = document.getElementById("resultTitle");

const resultBadge = document.getElementById("resultBadge");

const resultUrl = document.getElementById("resultUrl");

const phishingProbability = document.getElementById("phishingProbability");

const confidence = document.getElementById("confidence");

const probabilityText = document.getElementById("probabilityText");

const probabilityBar = document.getElementById("probabilityBar");

const probabilityProgress = document.getElementById("probabilityProgress");

const modelName = document.getElementById("modelName");

const modelThreshold = document.getElementById("modelThreshold");

const historyTableBody = document.getElementById("historyTableBody");

const clearHistoryButton = document.getElementById("clearHistoryButton");


/* ==================================================
   3. INITIALIZE APPLICATION
================================================== */

document.addEventListener("DOMContentLoaded", () => {

    loadScanHistory();

});


/* ==================================================
   4. URL VALIDATION
================================================== */

function validateURL(value) {

    try {

        const parsedURL = new URL(value);

        if (
            parsedURL.protocol !== "http:" &&
            parsedURL.protocol !== "https:"
        ) {
            return false;
        }

        return Boolean(parsedURL.hostname);

    } catch {

        return false;

    }

}


/* ==================================================
   5. SHOW ERROR MESSAGE
================================================== */

function showError(message) {

    errorMessage.textContent = message;

    errorMessage.classList.remove("hidden");

}


/* ==================================================
   6. CLEAR ERROR MESSAGE
================================================== */

function clearError() {

    errorMessage.textContent = "";

    errorMessage.classList.add("hidden");

}


/* ==================================================
   7. LOADING STATE
================================================== */

function setLoading(isLoading) {

    scanButton.disabled = isLoading;

    if (isLoading) {

        loadingIndicator.classList.remove("hidden");

        scanButton.textContent = "Scanning...";

    } else {

        loadingIndicator.classList.add("hidden");

        scanButton.innerHTML =
            '<span class="button-icon">⌕</span> Scan URL';

    }

}


/* ==================================================
   8. SCAN URL
================================================== */

async function scanURL() {

    const url = urlInput.value.trim();

    clearError();

    if (!url) {

        showError("Please enter a website URL.");

        urlInput.focus();

        return;

    }

    if (!validateURL(url)) {

        showError(
            "Please enter a valid HTTP or HTTPS URL, including its domain."
        );

        urlInput.focus();

        return;

    }

    setLoading(true);

    resultSection.classList.add("hidden");

    try {

        const response = await fetch(API_URL, {

            method: "POST",

            headers: {
                "Content-Type": "application/json",
                "Accept": "application/json"
            },

            body: JSON.stringify({
                url: url
            })

        });


        const data = await response.json();


        if (!response.ok) {

            const detail = typeof data.detail === "string"
                ? data.detail
                : "Unable to analyze the URL. Please check your input.";

            throw new Error(detail);

        }


        if (
            data.success !== true ||
            !["Phishing", "Legitimate"].includes(data.prediction) ||
            !Number.isFinite(data.phishing_probability) ||
            !Number.isFinite(data.confidence)
        ) {

            throw new Error(
                "Received an unexpected response from the API."
            );

        }


        // Display prediction results
        displayResults(data);


        // Save scan in history
        saveScanToHistory(data);


        // Refresh history table and analytics
        loadScanHistory();


        // Scroll to results
        resultSection.scrollIntoView({
            behavior: "smooth",
            block: "start"
        });


    } catch (error) {

        console.error("CyberShield API Error:", error);

        if (error instanceof TypeError) {

            showError(
                "Cannot connect to CyberShield API. Make sure the backend server is running."
            );

        } else {

            showError(error.message);

        }

    } finally {

        setLoading(false);

    }

}


/* ==================================================
   9. DISPLAY PREDICTION RESULTS
================================================== */

function displayResults(data) {

    const isPhishing = data.prediction === "Phishing";

    const phishingPercent = data.phishing_probability * 100;

    const confidencePercent = data.confidence * 100;


    // Result title
    resultTitle.textContent = isPhishing
        ? "Potential Phishing Website Detected"
        : "Website Classified as Legitimate";


    // Result badge
    resultBadge.textContent = data.prediction;

    resultBadge.className = isPhishing
        ? "result-badge phishing"
        : "result-badge legitimate";


    // URL
    resultUrl.textContent = data.url;


    // Probability and confidence
    phishingProbability.textContent =
        `${phishingPercent.toFixed(2)}%`;

    confidence.textContent =
        `${confidencePercent.toFixed(2)}%`;


    probabilityText.textContent =
        `${phishingPercent.toFixed(2)}%`;


    // Progress bar
    probabilityBar.style.width =
        `${Math.max(0, Math.min(100, phishingPercent))}%`;

    probabilityBar.className = isPhishing
        ? "progress-fill"
        : "progress-fill legitimate";


    probabilityProgress.setAttribute(
        "aria-valuenow",
        phishingPercent.toFixed(2)
    );


    // Model information
    modelName.textContent = data.model;

    modelThreshold.textContent = data.threshold;


    // Show results
    resultSection.classList.remove("hidden");

}


/* ==================================================
   10. GET SCAN HISTORY
================================================== */

function getScanHistory() {

    try {

        const history = localStorage.getItem(HISTORY_STORAGE_KEY);

        if (!history) {
            return [];
        }

        const parsedHistory = JSON.parse(history);

        return Array.isArray(parsedHistory)
            ? parsedHistory
            : [];

    } catch (error) {

        console.error("History loading error:", error);

        return [];

    }

}


/* ==================================================
   11. SAVE SCAN HISTORY
================================================== */

function saveScanToHistory(data) {

    try {

        const history = getScanHistory();

        const scanRecord = {

            url: data.url,

            prediction: data.prediction,

            phishing_probability: data.phishing_probability,

            confidence: data.confidence,

            scanned_at: new Date().toISOString()

        };


        history.unshift(scanRecord);


        const limitedHistory = history.slice(
            0,
            MAX_HISTORY_ITEMS
        );


        localStorage.setItem(
            HISTORY_STORAGE_KEY,
            JSON.stringify(limitedHistory)
        );

    } catch (error) {

        console.error("Unable to save scan history:", error);

        showError(
            "Scan completed, but browser history could not be saved."
        );

    }

}


/* ==================================================
   12. DISPLAY SCAN HISTORY
================================================== */

function loadScanHistory() {

    const history = getScanHistory();

    // Update dashboard analytics
    updateDashboardAnalytics(history);

    // Clear existing table content
    historyTableBody.replaceChildren();


    // Empty history state
    if (history.length === 0) {

        const row = document.createElement("tr");

        const cell = document.createElement("td");

        cell.colSpan = 4;

        cell.className = "empty-history";


        // Empty state container
        const emptyContainer = document.createElement("div");

        emptyContainer.className = "history-empty-state";


        // Shield icon
        const icon = document.createElement("div");

        icon.className = "empty-state-icon";

        icon.textContent = "🛡";


        // Heading
        const heading = document.createElement("h3");

        heading.textContent = "No Scan History Yet";


        // Description
        const description = document.createElement("p");

        description.textContent =
            "Your URL security scans will appear here. Start scanning to monitor potential phishing threats.";


        // Scanner button
        const button = document.createElement("button");

        button.type = "button";

        button.className = "empty-state-button";

        button.textContent = "Start Scanning";


        button.addEventListener("click", () => {

            document.getElementById("scanner").scrollIntoView({

                behavior: "smooth",

                block: "start"

            });

            urlInput.focus();

        });


        // Build empty state
        emptyContainer.append(
            icon,
            heading,
            description,
            button
        );


        cell.appendChild(emptyContainer);

        row.appendChild(cell);

        historyTableBody.appendChild(row);

        return;

    }


    // Display existing scan records
    history.forEach((scan) => {

        const row = document.createElement("tr");


        // URL column
        const urlCell = document.createElement("td");

        urlCell.className = "history-url";

        urlCell.textContent = scan.url;


        // Prediction column
        const predictionCell = document.createElement("td");

        const badge = document.createElement("span");

        badge.className = scan.prediction === "Phishing"
            ? "history-result phishing"
            : "history-result legitimate";

        badge.textContent = scan.prediction;

        predictionCell.appendChild(badge);


        // Probability column
        const probabilityCell = document.createElement("td");

        probabilityCell.textContent =
            `${(scan.phishing_probability * 100).toFixed(2)}%`;


        // Time column
        const timeCell = document.createElement("td");

        const date = new Date(scan.scanned_at);

        timeCell.textContent = Number.isNaN(date.getTime())
            ? "Unknown"
            : date.toLocaleString();


        row.append(
            urlCell,
            predictionCell,
            probabilityCell,
            timeCell
        );

        historyTableBody.appendChild(row);

    });

}


/* ==================================================
   13. DASHBOARD ANALYTICS
================================================== */

function animateCounter(element, target) {

    const duration = 700;

    const startTime = performance.now();

    const startValue = Number(element.textContent) || 0;


    function update(currentTime) {

        const elapsed = currentTime - startTime;

        const progress = Math.min(elapsed / duration, 1);

        const easedProgress = 1 - Math.pow(1 - progress, 3);

        const currentValue = Math.round(
            startValue + (target - startValue) * easedProgress
        );

        element.textContent = currentValue;


        if (progress < 1) {

            requestAnimationFrame(update);

        } else {

            element.textContent = target;

        }

    }

    requestAnimationFrame(update);

}


function updateDashboardAnalytics(history) {

    const total = history.length;

    const phishing = history.filter(
        scan => scan.prediction === "Phishing"
    ).length;

    const legitimate = history.filter(
        scan => scan.prediction === "Legitimate"
    ).length;


    // Animate analytics counters
    animateCounter(
        document.getElementById("totalScans"),
        total
    );

    animateCounter(
        document.getElementById("phishingScans"),
        phishing
    );

    animateCounter(
        document.getElementById("legitimateScans"),
        legitimate
    );


    // Calculate percentages
    const phishingPercent = total > 0
        ? (phishing / total) * 100
        : 0;

    const legitimatePercent = total > 0
        ? (legitimate / total) * 100
        : 0;


    // Update percentage labels
    document.getElementById("phishingPercentage").textContent =
        phishingPercent.toFixed(1) + "%";

    document.getElementById("legitimatePercentage").textContent =
        legitimatePercent.toFixed(1) + "%";


    // Update distribution bars
    document.getElementById("phishingBar").style.width =
        phishingPercent + "%";

    document.getElementById("legitimateBar").style.width =
        legitimatePercent + "%";

}


/* ==================================================
   14. CLEAR SCAN HISTORY
================================================== */

function clearScanHistory() {

    const history = getScanHistory();

    if (history.length === 0) {

        return;

    }


    const confirmed = window.confirm(
        "Are you sure you want to clear all scan history?"
    );


    if (!confirmed) {

        return;

    }


    localStorage.removeItem(HISTORY_STORAGE_KEY);

    loadScanHistory();

    clearError();

}


/* ==================================================
   15. EVENT LISTENERS
================================================== */

// Scan button
scanButton.addEventListener("click", scanURL);


// Enter key
urlInput.addEventListener("keydown", (event) => {

    if (event.key === "Enter") {

        scanURL();

    }

});


// Clear history button
clearHistoryButton.addEventListener(
    "click",
    clearScanHistory
);


// Clear validation errors when typing
urlInput.addEventListener("input", clearError);
