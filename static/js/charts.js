/* Pure offline SVG chart renderers — zero external CDN dependencies. */

(function () {
  "use strict";

  function createSvg(width, height) {
    var ns = "http://www.w3.org/2000/svg";
    var svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 " + width + " " + height);
    svg.setAttribute("width", "100%");
    svg.setAttribute("style", "max-width:" + width + "px; height:auto; display:block;");
    return svg;
  }

  function el(tag, attrs, text) {
    var ns = "http://www.w3.org/2000/svg";
    var node = document.createElementNS(ns, tag);
    Object.keys(attrs || {}).forEach(function (k) {
      node.setAttribute(k, attrs[k]);
    });
    if (text !== undefined && text !== null) {
      node.textContent = String(text);
    }
    return node;
  }

  /* 1. Radar Chart for 6 Subscale Scores (0..100) */
  window.renderRadarChart = function (containerId, labels, values) {
    var container = document.getElementById(containerId);
    if (!container || !labels || !labels.length) return;
    container.innerHTML = "";

    var w = 520, h = 335;
    var cx = w / 2, cy = h / 2 + 4, r = 96;
    var svg = createSvg(w, h);
    var n = labels.length;

    var shortNames = {
      "Academic Pressure": "Academic Pressure",
      "Anxiety & Distress": "Anxiety & Distress",
      "Depressive Mood": "Depressive Mood",
      "Sleep & Lifestyle Disruption": "Sleep & Lifestyle",
      "Social Isolation & Stigma": "Social & Stigma",
      "Coping Deficit & Safety": "Coping & Safety"
    };

    // Concentric reference polygons at 25, 50, 75, 100
    [25, 50, 75, 100].forEach(function (level) {
      var pts = [];
      for (var i = 0; i < n; i++) {
        var angle = -Math.PI / 2 + (2 * Math.PI * i) / n;
        var rad = (r * level) / 100;
        pts.push((cx + rad * Math.cos(angle)).toFixed(1) + "," + (cy + rad * Math.sin(angle)).toFixed(1));
      }
      svg.appendChild(
        el("polygon", {
          points: pts.join(" "),
          fill: level === 100 ? "#f8fafc" : "none",
          stroke: "#cbd5e1",
          "stroke-width": level === 50 ? "1.2" : "0.9",
        })
      );
      svg.appendChild(
        el("text", {
          x: cx + 4,
          y: cy - (r * level) / 100 + 3,
          fill: "#64748b",
          "font-size": "9",
        }, level)
      );
    });

    // Spokes & Labels
    for (var i = 0; i < n; i++) {
      var angle = -Math.PI / 2 + (2 * Math.PI * i) / n;
      var x2 = cx + r * Math.cos(angle);
      var y2 = cy + r * Math.sin(angle);
      svg.appendChild(el("line", { x1: cx, y1: cy, x2: x2, y2: y2, stroke: "#cbd5e1", "stroke-width": "0.9" }));

      var lx = cx + (r + 18) * Math.cos(angle);
      var ly = cy + (r + 18) * Math.sin(angle);
      var anchor = Math.cos(angle) > 0.25 ? "start" : Math.cos(angle) < -0.25 ? "end" : "middle";
      var shortLabel = shortNames[labels[i]] || labels[i];

      svg.appendChild(
        el("text", {
          x: lx.toFixed(1),
          y: (ly + 3).toFixed(1),
          fill: "#1e293b",
          "font-size": "10.5",
          "font-weight": "600",
          "text-anchor": anchor,
        }, shortLabel)
      );
    }

    // Data polygon
    var dataPts = [];
    for (var j = 0; j < n; j++) {
      var a = -Math.PI / 2 + (2 * Math.PI * j) / n;
      var val = Math.max(0, Math.min(100, Number(values[j]) || 0));
      var rr = (r * val) / 100;
      dataPts.push((cx + rr * Math.cos(a)).toFixed(1) + "," + (cy + rr * Math.sin(a)).toFixed(1));
    }
    svg.appendChild(
      el("polygon", {
        points: dataPts.join(" "),
        fill: "rgba(31, 95, 122, 0.24)",
        stroke: "#1f5f7a",
        "stroke-width": "2.2",
      })
    );

    // Data vertices
    for (var k = 0; k < n; k++) {
      var a2 = -Math.PI / 2 + (2 * Math.PI * k) / n;
      var val2 = Math.max(0, Math.min(100, Number(values[k]) || 0));
      var rr2 = (r * val2) / 100;
      svg.appendChild(
        el("circle", {
          cx: (cx + rr2 * Math.cos(a2)).toFixed(1),
          cy: (cy + rr2 * Math.sin(a2)).toFixed(1),
          r: "4",
          fill: "#1b365d",
          stroke: "#ffffff",
          "stroke-width": "1.2",
        })
      );
    }

    container.appendChild(svg);
  };

  /* 2. Mamdani Fuzzy Output Membership Curve + Defuzzified Centroid */
  window.renderFuzzyCurve = function (containerId, curvePoints, centroidScore) {
    var container = document.getElementById(containerId);
    if (!container || !curvePoints || !curvePoints.length) return;
    container.innerHTML = "";

    var w = 480, h = 250;
    var padL = 44, padR = 18, padT = 32, padB = 38;
    var pw = w - padL - padR;
    var ph = h - padT - padB;
    var svg = createSvg(w, h);

    // Background tier bands
    var bands = [
      { from: 0, to: 33, color: "rgba(30, 107, 58, 0.06)", label: "Lower" },
      { from: 33, to: 58, color: "rgba(180, 83, 9, 0.07)", label: "Further" },
      { from: 58, to: 82, color: "rgba(194, 65, 12, 0.07)", label: "High" },
      { from: 82, to: 100, color: "rgba(185, 28, 28, 0.08)", label: "Urgent" },
    ];
    bands.forEach(function (b) {
      var x = padL + (b.from / 100) * pw;
      var bw = ((b.to - b.from) / 100) * pw;
      svg.appendChild(el("rect", { x: x, y: padT, width: bw, height: ph, fill: b.color }));
      svg.appendChild(
        el("text", {
          x: x + bw / 2,
          y: padT + 14,
          fill: "#64748b",
          "font-size": "9.5",
          "text-anchor": "middle",
        }, b.label)
      );
    });

    // Axes
    svg.appendChild(el("line", { x1: padL, y1: padT + ph, x2: padL + pw, y2: padT + ph, stroke: "#475569", "stroke-width": "1.2" }));
    svg.appendChild(el("line", { x1: padL, y1: padT, x2: padL, y2: padT + ph, stroke: "#475569", "stroke-width": "1.2" }));

    // X ticks
    [0, 25, 50, 75, 100].forEach(function (tick) {
      var tx = padL + (tick / 100) * pw;
      svg.appendChild(el("line", { x1: tx, y1: padT + ph, x2: tx, y2: padT + ph + 4, stroke: "#475569" }));
      svg.appendChild(el("text", { x: tx, y: padT + ph + 16, fill: "#475569", "font-size": "10", "text-anchor": "middle" }, tick));
    });

    // Y ticks
    [0, 0.5, 1.0].forEach(function (yt) {
      var ty = padT + ph - yt * ph;
      svg.appendChild(el("text", { x: padL - 7, y: ty + 3, fill: "#475569", "font-size": "9.5", "text-anchor": "end" }, yt.toFixed(1)));
    });

    // Curve polygon
    var pathPts = [padL + "," + (padT + ph)];
    curvePoints.forEach(function (pt) {
      var px = padL + (Number(pt.x) / 100) * pw;
      var py = padT + ph - Math.max(0, Math.min(1, Number(pt.mu))) * ph;
      pathPts.push(px.toFixed(1) + "," + py.toFixed(1));
    });
    pathPts.push((padL + pw) + "," + (padT + ph));

    svg.appendChild(
      el("polygon", {
        points: pathPts.join(" "),
        fill: "rgba(31, 95, 122, 0.30)",
        stroke: "#1f5f7a",
        "stroke-width": "2",
      })
    );

    // Centroid vertical line
    var cx = padL + (Math.max(0, Math.min(100, Number(centroidScore))) / 100) * pw;
    svg.appendChild(
      el("line", {
        x1: cx,
        y1: padT,
        x2: cx,
        y2: padT + ph,
        stroke: "#b91c1c",
        "stroke-width": "2",
        "stroke-dasharray": "5,4",
      })
    );
    svg.appendChild(
      el("text", {
        x: Math.min(padL + pw - 55, Math.max(padL + 55, cx)),
        y: padT - 10,
        fill: "#991b1b",
        "font-size": "10.5",
        "font-weight": "700",
        "text-anchor": "middle",
      }, "Centroid = " + Number(centroidScore).toFixed(1))
    );

    svg.appendChild(
      el("text", {
        x: padL + pw / 2,
        y: h - 5,
        fill: "#475569",
        "font-size": "10",
        "text-anchor": "middle",
      }, "Aggregated Mamdani Risk Universe (0 - 100)")
    );

    container.appendChild(svg);
  };

  /* 3. Horizontal Bar Chart (Hilbert Distances / Tier Counts / Model Scores) */
  window.renderHorizontalBars = function (containerId, entries, options) {
    var container = document.getElementById(containerId);
    if (!container || !entries || !entries.length) return;
    container.innerHTML = "";
    options = options || {};

    var maxVal = options.maxVal || Math.max.apply(null, entries.map(function (e) { return Number(e.value) || 0; }).concat([1]));
    var highlightMin = Boolean(options.highlightMin);
    var minVal = Math.min.apply(null, entries.map(function (e) { return Number(e.value) || 0; }));

    var w = 460;
    var rowH = 38;
    var h = entries.length * rowH + 18;
    var labelW = 165;
    var barAreaW = w - labelW - 65;
    var svg = createSvg(w, h);

    entries.forEach(function (item, idx) {
      var y = 10 + idx * rowH;
      var val = Number(item.value) || 0;
      var barW = Math.max(4, (val / maxVal) * barAreaW);
      var isBest = highlightMin && Math.abs(val - minVal) < 1e-6;
      var barColor = item.color || (isBest ? "#1e6b3a" : "#1f5f7a");

      svg.appendChild(
        el("text", {
          x: labelW - 8,
          y: y + 17,
          fill: "#1f2937",
          "font-size": "11",
          "font-weight": isBest ? "700" : "500",
          "text-anchor": "end",
        }, item.label)
      );
      svg.appendChild(
        el("rect", { x: labelW, y: y + 5, width: barAreaW, height: 18, rx: 3, fill: "#e5eaf0" })
      );
      svg.appendChild(
        el("rect", { x: labelW, y: y + 5, width: barW.toFixed(1), height: 18, rx: 3, fill: barColor })
      );
      svg.appendChild(
        el("text", {
          x: labelW + barAreaW + 8,
          y: y + 17,
          fill: "#1f2937",
          "font-size": "11",
          "font-weight": "700",
        }, options.decimals !== undefined ? val.toFixed(options.decimals) : val)
      );
    });

    container.appendChild(svg);
  };

  /* 4. Longitudinal Trend Line Chart (Student Follow-up History) */
  window.renderTrendChart = function (containerId, points) {
    var container = document.getElementById(containerId);
    if (!container || !points || !points.length) return;
    container.innerHTML = "";

    var w = 600, h = 215;
    var padL = 48, padR = 56, padT = 26, padB = 36;
    var pw = w - padL - padR, ph = h - padT - padB;
    var svg = createSvg(w, h);

    // Reference grid lines at 0, 33, 58, 82, 100
    [0, 33, 58, 82, 100].forEach(function (v) {
      var y = padT + ph - (v / 100) * ph;
      svg.appendChild(el("line", { x1: padL, y1: y, x2: padL + pw, y2: y, stroke: "#e2e8f0", "stroke-width": "1" }));
      svg.appendChild(el("text", { x: padL - 6, y: y + 3, fill: "#64748b", "font-size": "9.5", "text-anchor": "end" }, v));
    });

    var coords = points.map(function (pt, idx) {
      var x = points.length === 1 ? padL + pw / 2 : padL + (idx / (points.length - 1)) * pw;
      var y = padT + ph - (Math.max(0, Math.min(100, Number(pt.score))) / 100) * ph;
      return { x: x, y: y, date: pt.date, score: pt.score };
    });

    if (coords.length > 1) {
      var d = coords.map(function (c, i) { return (i === 0 ? "M" : "L") + c.x.toFixed(1) + "," + c.y.toFixed(1); }).join(" ");
      svg.appendChild(el("path", { d: d, fill: "none", stroke: "#1f5f7a", "stroke-width": "2.4" }));
    }

    coords.forEach(function (c) {
      svg.appendChild(el("circle", { cx: c.x.toFixed(1), cy: c.y.toFixed(1), r: "4.5", fill: "#1b365d", stroke: "#ffffff", "stroke-width": "1.5" }));
      svg.appendChild(el("text", { x: c.x.toFixed(1), y: (c.y - 8).toFixed(1), fill: "#1b365d", "font-size": "10", "font-weight": "700", "text-anchor": "middle" }, Number(c.score).toFixed(1)));
      svg.appendChild(el("text", { x: c.x.toFixed(1), y: padT + ph + 18, fill: "#475569", "font-size": "9.5", "text-anchor": "middle" }, c.date));
    });

    container.appendChild(svg);
  };
})();
