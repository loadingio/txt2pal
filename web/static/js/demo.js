(function() {
  var model = null;
  var params = new URLSearchParams(location.search);
  var name = params.get("model") || "mlp-v2-color5";
  var $ = function(id) { return document.getElementById(id); };

  var textColor = function(hex) {
    var n = parseInt(hex.slice(1), 16);
    var y = 0.299 * (n >> 16) + 0.587 * ((n >> 8) & 255) + 0.114 * (n & 255);
    return y > 140 ? "#000" : "#fff";
  };

  var show = function(pal) {
    var bar = document.createElement("div");
    bar.className = "pal";
    pal.forEach(function(c) {
      var d = document.createElement("div");
      d.style.background = c;
      d.style.color = textColor(c);
      d.textContent = c;
      d.addEventListener("click", function() { navigator.clipboard.writeText(c); });
      bar.appendChild(d);
    });
    $("main").innerHTML = "";
    $("main").appendChild(bar);
  };

  var run = function(sample) {
    if(!model) { return; }
    var text = $("text").value;
    var t = performance.now();
    var pal = model.generate(text, {sample: sample});
    var ms = performance.now() - t;
    show(pal);
    var cs = model.candidates(text).sort(function(a, b) { return b.prob - a.prob; });
    $("cands").innerHTML = "";
    cs.forEach(function(c) {
      var row = document.createElement("div");
      row.className = "cand-row";
      var bar = document.createElement("div");
      bar.className = "cand";
      c.palette.forEach(function(h) {
        var d = document.createElement("div");
        d.style.background = h;
        bar.appendChild(d);
      });
      bar.addEventListener("click", function() { show(c.palette); });
      var p = document.createElement("span");
      p.textContent = (c.prob * 100).toFixed(1) + "%";
      row.appendChild(p);
      row.appendChild(bar);
      $("cands").appendChild(row);
    });
    $("info").textContent = info + " · 推論 " + ms.toFixed(2) + " ms";
  };

  var info = "";
  var t0 = performance.now();
  txt2pal.load("dist/model/" + name).then(function(m) {
    model = m;
    info = "模型 " + name + " · " + m.cfg.params.toLocaleString() + " 參數 · 載入 " + (performance.now() - t0).toFixed(0) + " ms";
    run(false);
  }).catch(function(e) {
    $("info").textContent = "載入失敗: " + e;
  });
  $("gen").addEventListener("click", function() { run(false); });
  $("reroll").addEventListener("click", function() { run(true); });
  $("text").addEventListener("keydown", function(e) { if(e.key == "Enter") { run(false); } });
})();
