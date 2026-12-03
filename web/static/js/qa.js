(function() {
  var data = null;
  var state = {tab: "stats", extractor: "salient-v2", weighted: true};
  try { Object.assign(state, JSON.parse(localStorage.getItem("palette-qa") || "{}")); } catch(e) {}

  var el = function(tag, attrs, children) {
    var n = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function(k) {
      if(k == "text") { n.textContent = attrs[k]; } else { n.setAttribute(k, attrs[k]); }
    });
    (children || []).forEach(function(c) { if(c) { n.appendChild(c); } });
    return n;
  };

  var toast = function(msg) {
    var t = document.getElementById("toast");
    t.textContent = msg;
    t.style.display = "block";
    clearTimeout(toast.h);
    toast.h = setTimeout(function() { t.style.display = "none"; }, 1200);
  };

  var palette = function(colors, weights, label) {
    var bar = el("div", {class: "pal", title: colors.join(" ")});
    colors.forEach(function(c, i) {
      var d = el("div", {title: c});
      d.style.background = c;
      if(state.weighted && weights) { d.style.flex = weights[i] + " 1 0"; }
      bar.appendChild(d);
    });
    bar.addEventListener("click", function() {
      navigator.clipboard.writeText(colors.join(" ")).then(function() { toast("copied " + colors.join(" ")); });
    });
    return el("div", {}, [label ? el("div", {class: "pal-label", text: label}) : null, bar]);
  };

  // 依目前選擇的萃取器回傳要顯示的色盤 [{label, palette, weights}]
  var palettes = function(r) {
    var all = [{label: "salient-v2", palette: r.palette, weights: r.weights}];
    Object.keys(r.alt || {}).forEach(function(k) { all.push({label: k, palette: r.alt[k].palette, weights: r.alt[k].weights}); });
    if(state.extractor == "all") { return all; }
    return all.filter(function(p) { return p.label == state.extractor; });
  };

  var thumb = function(src) {
    return el("img", {class: "thumb", src: "/qa/thumbs/" + src, loading: "lazy"});
  };

  var views = {
    stats: function(root) {
      var keys = ["n", "min_de", "dup_ratio", "chroma", "gray_ratio", "l_range"];
      var t = el("table", {class: "stats bg-white"}, [
        el("tr", {}, [el("th", {text: "source / extractor"})].concat(keys.map(function(k) { return el("th", {text: k}); })))
      ]);
      Object.keys(data.stats).forEach(function(name) {
        var s = data.stats[name];
        t.appendChild(el("tr", {}, [el("td", {text: name})].concat(keys.map(function(k) { return el("td", {text: s[k]}); }))));
      });
      root.appendChild(t);
      root.appendChild(el("p", {class: "text-muted mt-2", text:
        "min_de: 色盤內最近兩色 OKLab 距離; dup_ratio: 最近兩色 < 0.04 的比例; gray_ratio: 彩度 < 0.03 的顏色比例; l_range: 明度範圍。"}));
      var p = el("table", {class: "stats bg-white mt-3"}, [el("tr", {}, [el("th", {text: "同 concept 比較"}), el("th", {text: "n"}), el("th", {text: "配對距離"})])]);
      Object.keys(data.pairs || {}).forEach(function(k) {
        p.appendChild(el("tr", {}, [el("td", {text: k}), el("td", {text: data.pairs[k].n}), el("td", {text: data.pairs[k].mean})]));
      });
      root.appendChild(p);
      root.appendChild(el("p", {class: "text-muted mt-2", text: "配對距離: 兩色盤最佳一對一配對後的平均 OKLab 距離; random image pair 為不同 concept 隨機配對的基準。"}));
    },
    ddb: function(root) {
      var g = el("div", {class: "grid"});
      data.ddb.forEach(function(r) {
        g.appendChild(el("div", {class: "card-item"}, [thumb(r.thumb)].concat(
          palettes(r).map(function(p) { return palette(p.palette, p.weights, state.extractor == "all" ? p.label : null); }),
          [el("div", {class: "text", text: r.text || "( 清理後為空 )"}), el("div", {class: "raw", title: r.raw_prompt, text: r.raw_prompt})]
        )));
      });
      root.appendChild(g);
    },
    local: function(root) {
      data.concepts.forEach(function(c) {
        var cols = el("div", {class: "cols"});
        c.images.forEach(function(r) {
          cols.appendChild(el("div", {}, [thumb(r.thumb)].concat(
            palettes(r).map(function(p) { return palette(p.palette, p.weights, state.extractor == "all" ? p.label : null); }),
            [el("div", {class: "pal-label", text: r.style + " · " + r.seconds + "s"})]
          )));
        });
        var llm = el("div", {}, [el("div", {class: "pal-label", text: "LLM 直接產生"})].concat(c.llm.map(function(p) {
          return palette(p.palette, null, p.model + " seed " + p.seed);
        })));
        cols.appendChild(llm);
        root.appendChild(el("div", {class: "concept"}, [
          el("div", {class: "text mt-0 mb-2", text: c.id + " · " + c.text + (c.text != c.template_text ? "  ( 模板: " + c.template_text + " )" : "") + " · " + c.pattern}),
          cols
        ]));
      });
    },
    bench: function(root) {
      var g = el("div", {class: "grid"});
      data.bench.forEach(function(r) {
        g.appendChild(el("div", {class: "card-item"}, [
          thumb(r.thumb), palette(r.palette, null),
          el("div", {class: "text", text: r.text}),
          el("div", {class: "raw", text: r.gen.model + " · " + r.gen.mode + " · " + r.gen.size + "px · " + r.gen.wall + "s"})
        ]));
      });
      root.appendChild(g);
    }
  };

  var render = function() {
    try { localStorage.setItem("palette-qa", JSON.stringify(state)); } catch(e) {}
    document.querySelectorAll("[data-tab]").forEach(function(b) {
      b.classList.toggle("active", b.getAttribute("data-tab") == state.tab);
    });
    document.getElementById("extractor").value = state.extractor;
    document.getElementById("weighted").checked = state.weighted;
    var root = document.getElementById("view");
    root.innerHTML = "";
    views[state.tab](root);
  };

  document.querySelectorAll("[data-tab]").forEach(function(b) {
    b.addEventListener("click", function() { state.tab = b.getAttribute("data-tab"); render(); });
  });
  document.getElementById("extractor").addEventListener("change", function(e) { state.extractor = e.target.value; render(); });
  document.getElementById("weighted").addEventListener("change", function(e) { state.weighted = e.target.checked; render(); });

  fetch("/qa/data.json").then(function(r) { return r.json(); }).then(function(d) {
    data = d;
    var c = d.counts;
    document.getElementById("counts").textContent = "DiffusionDB " + c.ddb_total + " 張 ( 排除 NSFW " + c.ddb_nsfw_excluded +
      ", gallery 顯示有縮圖者 ) · 本地生成 " + c.local + " 張 · LLM 色盤 " + c.llm + " 組";
    render();
  });
})();
