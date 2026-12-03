(function() {
  var model = null;
  var params = new URLSearchParams(location.search);
  var name = params.get("model") || "ldio-txt2pal-v1";
  var $ = function(id) { return document.getElementById(id); };
  var el = function(tag, cls, text) {
    var d = document.createElement(tag);
    if(cls) { d.className = cls; }
    if(text != null) { d.textContent = text; }
    return d;
  };

  var luma = function(hex) {
    var n = parseInt(hex.slice(1), 16);
    return 0.299 * (n >> 16) + 0.587 * ((n >> 8) & 255) + 0.114 * (n & 255);
  };
  var textColor = function(hex) { return luma(hex) > 140 ? "#000" : "#fff"; };

  // 先用 execCommand ( 同步, 點擊當下一定有效 ), 不行再用 Clipboard API
  var writeClipboard = function(text) {
    var ta = el("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = 0;
    document.body.appendChild(ta);
    ta.select();
    var ok = false;
    try { ok = document.execCommand("copy"); } catch(e) {}
    document.body.removeChild(ta);
    if(!ok && navigator.clipboard) { navigator.clipboard.writeText(text); }
  };

  var copy = function(text, btn) {
    writeClipboard(text);
    var tip = btn.dataset.tip;
    btn.dataset.tip = "Copied";
    setTimeout(function() { btn.dataset.tip = tip; }, 1000);
  };

  var ICON = {
    copy: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>',
    link: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><path d="M15 3h6v6"/><path d="M10 14 21 3"/></svg>'
  };
  ICON.github = '<svg viewBox="0 0 16 16" fill="currentColor"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg>';
  var iconBtn = function(tag, icon, tip) {
    var b = el(tag, "icon-btn");
    b.innerHTML = ICON[icon];
    b.dataset.tip = tip;
    return b;
  };

  // 色盤條 + 複製 / makecolor 連結按鈕
  var palette = function(pal, size, meta) {
    var box = el("div");
    var bar = el("div", "pal pal-" + size);
    pal.forEach(function(c) {
      var d = el("div", null, c);
      d.style.background = c;
      d.style.setProperty("--fg", textColor(c));
      d.title = "Copy " + c;
      d.addEventListener("click", function() { writeClipboard(c); });
      bar.appendChild(d);
    });
    var tools = el("div", "tools");
    tools.appendChild(el("span", "meta", meta || ""));
    var btnCopy = iconBtn("button", "copy", "Copy palette");
    btnCopy.addEventListener("click", function() { copy(pal.join(", "), btnCopy); });
    var link = iconBtn("a", "link", "Open in makecolor.cc");
    link.href = "https://makecolor.cc/create/?pal=" + pal.map(function(c) { return c.slice(1).toLowerCase(); }).join("-");
    link.target = "_blank";
    link.rel = "noopener";
    tools.appendChild(btnCopy);
    tools.appendChild(link);
    box.appendChild(bar);
    box.appendChild(tools);
    return box;
  };

  // 背景: 最亮 → 最暗的漸層, 兩層交替淡入
  var bgIdx = 0, bgCur = null;
  var background = function(pal) {
    var sorted = pal.slice().sort(function(a, b) { return luma(b) - luma(a); });
    var bg = "linear-gradient(135deg, " + sorted[0] + ", " + sorted[sorted.length - 1] + ")";
    if(bg == bgCur) { return; }
    bgCur = bg;
    var next = $("bg" + (1 - bgIdx)), cur = $("bg" + bgIdx);
    next.style.background = bg;
    next.style.opacity = 1;
    cur.style.opacity = 0;
    bgIdx = 1 - bgIdx;
  };

  var show = function(pal) {
    $("main").innerHTML = "";
    $("main").appendChild(palette(pal, "lg"));
    background(pal);
  };

  // 骰子按鈕依序輪流的提詞, 起點在開頁時隨機決定
  var PROMPTS = [
    "misty mountain lake at dawn",
    "tropical beach cocktail bar",
    "vintage 70s living room",
    "minimalist scandinavian kitchen",
    "cherry blossom festival",
    "deep sea bioluminescence",
    "desert canyon at sunset",
    "rainy tokyo street at night",
    "cozy cabin in winter",
    "lavender fields in provence",
    "art deco hotel lobby",
    "underwater coral reef",
    "fresh mint ice cream",
    "autumn pumpkin harvest",
    "northern lights over snow",
    "retro arcade",
    "moroccan spice market",
    "foggy london morning",
    "summer watermelon picnic",
    "enchanted forest with fireflies",
    "industrial loft with brick walls",
    "candy shop",
    "mediterranean seaside village",
    "haunted victorian mansion",
    "zen garden",
    "space nebula",
    "farmers market vegetables",
    "old library with leather books",
    "pink flamingo lagoon",
    "stormy ocean waves",
    "matcha latte",
    "golden hour wheat field",
    "neon synthwave sunset",
    "royal purple velvet",
    "rustic farmhouse wedding",
    "icy glacier cave",
    "jungle rainforest canopy",
    "chocolate and caramel dessert",
    "sakura and matcha",
    "bohemian bedroom",
    "mars colony",
    "spring tulip garden",
    "smoky jazz club",
    "fresh citrus morning",
    "venice canal at dusk",
    "dragon fruit smoothie",
    "arctic fox in snow",
    "tuscan vineyard",
    "cyberpunk alley",
    "peaceful meditation room",
    "blueberry pancakes",
    "volcanic island",
    "egyptian pyramids at noon",
    "1980s miami",
    "cotton candy clouds",
    "deep forest moss",
    "luxury jewelry store",
    "morning coffee and croissant",
    "thunderstorm over prairie",
    "peacock feathers",
    "nordic fjord",
    "halloween night",
    "christmas morning",
    "easter pastel eggs",
    "lunar new year celebration",
    "indian wedding",
    "hawaiian sunset surf",
    "mountain wildflowers",
    "abandoned subway station",
    "fairy tale castle",
    "ocean breeze spa",
    "rose gold elegance",
    "army camouflage",
    "hot air balloons at sunrise",
    "kids playground",
    "sushi restaurant",
    "autumn maple leaves",
    "midnight blue sky with stars",
    "fresh lemonade stand",
    "gothic stained glass",
    "desert oasis",
    "strawberry milkshake",
    "tech startup office",
    "mediterranean olive grove",
    "salmon sashimi",
    "lighthouse on a cliff",
    "fall flannel shirt",
    "icelandic black sand beach",
    "sunflower field",
    "underground cave crystals",
    "paris cafe in spring",
    "childhood nostalgia",
    "calm and trustworthy",
    "energetic and bold",
    "sad and lonely",
    "romantic dinner by candlelight",
    "fresh and clean",
    "mysterious and dark",
    "playful and fun",
    "elegant and timeless"
  ];
  var promptIdx = Math.floor(Math.random() * PROMPTS.length);

  // 預設文字的輸出, 模型載入前先顯示, 避免進頁時空白再跳出內容
  var PRESET = [
    [["#BCD6CD","#6798C3","#008C86","#009C80","#FDE9F3"],0.2764],[["#03946F","#045148","#9BC8CB","#7C9AA0","#266CA5"],0.2484],
    [["#7AC9FF","#9CD7FF","#003F59","#55B9CF","#009183"],0.1333],[["#1E827A","#D1F0FE","#50C1BB","#F8D2BC","#41CECA"],0.1142],
    [["#008996","#CE9F9F","#435D65","#C8C3D1","#5D866B"],0.0824],[["#63EFFF","#0081B4","#00EBFF","#00A1A2","#33A5C6"],0.0702],
    [["#009AEA","#00C4EF","#00863B","#729FC0","#A4A4F4"],0.0423],[["#00BF9D","#00BBDD","#00D3FF","#00A993","#54855A"],0.0328]
  ].map(function(c) { return {palette: c[0], prob: c[1]}; });

  var render = function(pal, cs) {
    show(pal);
    $("cands").innerHTML = "";
    cs.forEach(function(c) {
      var card = el("div", "cand");
      card.appendChild(palette(c.palette, "sm", (c.prob * 100).toFixed(1) + "%"));
      $("cands").appendChild(card);
    });
    var gh = el("a", "cand gh-card");
    gh.href = "https://github.com/loadingio/txt2pal";
    gh.target = "_blank";
    gh.rel = "noopener";
    gh.innerHTML = ICON.github + "<span>View on GitHub</span>";
    $("cands").appendChild(gh);
  };

  var run = function(sample) {
    if(!model) { return; }
    var text = $("text").value;
    var t = performance.now();
    var pal = model.generate(text, {sample: sample});
    var ms = performance.now() - t;
    render(pal, model.candidates(text).sort(function(a, b) { return b.prob - a.prob; }));
    $("info").textContent = info + " · inference " + ms.toFixed(2) + " ms";
  };

  render(PRESET[0].palette, PRESET);
  var info = "";
  var t0 = performance.now();
  txt2pal.load("dist/model/" + name).then(function(m) {
    model = m;
    info = "Model " + name + " · " + m.cfg.params.toLocaleString() + " params · loaded in " + (performance.now() - t0).toFixed(0) + " ms";
    run(false);
  }).catch(function(e) {
    $("info").textContent = "Failed to load model: " + e;
  });
  $("gen").addEventListener("click", function() { run(false); });
  $("reroll").addEventListener("click", function() { run(true); });
  $("dice").addEventListener("click", function() {
    $("text").value = PROMPTS[promptIdx];
    promptIdx = (promptIdx + 1) % PROMPTS.length;
    run(false);
  });
  $("text").addEventListener("keydown", function(e) { if(e.key == "Enter") { run(false); } });
  $("examples").addEventListener("change", function() {
    if(!this.value) { return; }
    $("text").value = this.value;
    run(false);
  });
})();
