// main.js – Full Frontend Logic for Stock Vision
console.log("✅ Stock Vision frontend loaded");

// Wait for page to load fully
document.addEventListener("DOMContentLoaded", function () {
    const predictBtn = document.getElementById("predictBtn");

    if (predictBtn) {
        predictBtn.addEventListener("click", function () {
            const tickerInput = document.getElementById("tickerInput");
            const ticker = tickerInput.value.trim().toUpperCase();

            if (!ticker) {
                alert("⚠ Please enter a stock symbol like AAPL or TSLA.");
                return;
            }

            // Show loading
            showLoading(true);
            fetchPrediction(ticker);
        });
    }
});


// Fetch prediction data from Flask Backend
function fetchPrediction(ticker) {
    fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ticker: ticker })
    })
    .then(response => response.json())
    .then(data => {
        console.log("🔹 Server Response:", data);

        if (data.error) {
            alert("❌ Error: " + data.error);
            showLoading(false);
            return;
        }

        // Update UI
        updatePredictionSection(data);
        updateNewsSection(data.news);

        showLoading(false);
    })
    .catch(err => {
        console.error("❌ Error fetching prediction:", err);
        alert("❌ Server error occurred.");
        showLoading(false);
    });
}

// Show Random Forest + LSTM predictions
function updatePredictionSection(data) {
    document.getElementById("predOpen").innerText =
        data.pred_next_open ? data.pred_next_open.toFixed(2) : "N/A";

    document.getElementById("predClose").innerText =
        data.pred_next_close ? data.pred_next_close.toFixed(2) : "N/A";

    // LSTM 7-day forecast list
    const lstmDiv = document.getElementById("lstmList");
    lstmDiv.innerHTML = "";
    if (data.lstm_7_open && data.lstm_7_open.length > 0) {
        data.lstm_7_open.forEach((val, idx) => {
            lstmDiv.innerHTML += `<p>Day ${idx + 1}: ${val.toFixed(2)}</p>`;
        });
    } else {
        lstmDiv.innerHTML = "<p>No LSTM prediction available</p>";
    }
}

// Show News Articles with Sentiment Tags
function updateNewsSection(newsList) {
    const newsDiv = document.getElementById("newsList");
    newsDiv.innerHTML = "";

    if (!newsList || newsList.length === 0) {
        newsDiv.innerHTML = "<p>No recent news available.</p>";
        return;
    }

    newsList.forEach(news => {
        const sentimentColor = news.sentiment === "positive" ? "green" :
                              news.sentiment === "negative" ? "red" : "gray";

        newsDiv.innerHTML += `
            <div class="news-card">
                <a href="${news.url}" target="_blank"><b>${news.title}</b></a>
                <p>Source: ${news.source} • ${news.published}</p>
                <p style="color:${sentimentColor}">Sentiment: ${news.sentiment || "neutral"}</p>
            </div>
        `;
    });
}

