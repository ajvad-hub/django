(function () {
  function readJson(id) {
    var element = document.getElementById(id);
    return element ? JSON.parse(element.textContent) : null;
  }

  function formatRupees(value) {
    return "₹" + Number(value).toLocaleString("en-IN", {
      minimumFractionDigits: 0,
      maximumFractionDigits: 2
    });
  }

  function lineChart(canvasId, labels, datasets) {
    var canvas = document.getElementById(canvasId);
    if (!canvas || typeof Chart === "undefined") return;
    new Chart(canvas, {
      type: "line",
      data: { labels: labels, datasets: datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { intersect: false, mode: "index" },
        scales: {
          x: { type: "category", grid: { display: false }, ticks: { maxTicksLimit: 9 } },
          y: { ticks: { callback: formatRupees }, title: { display: true, text: "INR per 10 grams" } }
        },
        plugins: {
          legend: { position: "bottom" },
          tooltip: { callbacks: { label: function (context) {
            return context.dataset.label + ": " + formatRupees(context.parsed.y);
          } } }
        }
      }
    });
    canvas.parentElement.style.height = "350px";
  }

  window.GoldCharts = {
    renderHistory: function (canvasId, dataId) {
      var history = readJson(dataId) || [];
      lineChart(canvasId, history.map(function (item) { return item.date; }), [{
        label: "Historical close",
        data: history.map(function (item) { return item.price; }),
        borderColor: "#b78624",
        backgroundColor: "#c99b3620",
        pointRadius: 0,
        borderWidth: 2,
        tension: 0.2,
        fill: true
      }]);
    },
    renderForecast: function (canvasId, historyId, forecastId) {
      var history = readJson(historyId) || [];
      var forecast = readJson(forecastId) || [];
      var labels = history.map(function (item) { return item.date; }).concat(
        forecast.map(function (item) { return item.date; })
      );
      lineChart(canvasId, labels, [
        {
          label: "Historical close",
          data: history.map(function (item) { return item.price; }).concat(
            forecast.map(function () { return null; })
          ),
          borderColor: "#b78624",
          pointRadius: 0,
          borderWidth: 2,
          tension: 0.2
        },
        {
          label: "Recursive forecast",
          data: history.map(function () { return null; }).concat(
            forecast.map(function (item) { return item.price; })
          ),
          borderColor: "#24241f",
          borderDash: [6, 4],
          pointRadius: 1,
          borderWidth: 2,
          tension: 0.2
        }
      ]);
    },
    renderEvaluation: function (canvasId, dataId) {
      var evaluation = readJson(dataId);
      if (!evaluation) return;
      lineChart(canvasId, evaluation.dates, [
        {
          label: "Actual holdout",
          data: evaluation.actual,
          borderColor: "#b78624",
          pointRadius: 0,
          borderWidth: 2,
          tension: 0.15
        },
        {
          label: "Predicted holdout",
          data: evaluation.predicted,
          borderColor: "#454a56",
          borderDash: [5, 4],
          pointRadius: 0,
          borderWidth: 2,
          tension: 0.15
        }
      ]);
    }
  };

  var form = document.getElementById("prediction-form");
  if (form) {
    form.addEventListener("submit", function () {
      var button = form.querySelector('button[type="submit"]');
      if (!button || button.disabled) return;
      button.disabled = true;
      button.querySelector(".button-label").classList.add("d-none");
      button.querySelector(".button-loading").classList.remove("d-none");
    });
  }
})();
