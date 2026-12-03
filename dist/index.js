/* 純 JS 推論: 與 src/train.py 的 Tokenizer / PaletteModel 一致, 無相依套件。
 *
 *   txt2pal.load("dist/model/ldio-txt2pal-v1").then(function(m) {
 *     m.generate("quiet autumn morning in kyoto")           // 選組分數最高的一組 → ["#RRGGBB", ...]
 *     m.generate("forest", {sample: true})                  // 依機率抽一組 ( 重抽 )
 *     m.candidates("forest")                                // 全部 K 組 [{palette, prob}]
 *   })
 */
(function() {
  var halfToFloat = function(h) {
    var s = (h & 0x8000) ? -1 : 1;
    var e = (h >> 10) & 0x1f;
    var f = h & 0x3ff;
    if(e == 0) { return s * Math.pow(2, -14) * (f / 1024); }
    if(e == 31) { return f ? NaN : s * Infinity; }
    return s * Math.pow(2, e - 15) * (1 + f / 1024);
  };

  var fnv1a = function(str) {
    var bytes = new TextEncoder().encode(str);
    var h = 0x811c9dc5;
    for(var i = 0; i < bytes.length; i++) {
      h ^= bytes[i];
      h = Math.imul(h, 0x01000193) >>> 0;
    }
    return h;
  };

  var words = function(text) { return text.toLowerCase().match(/[a-z0-9]+/g) || []; };

  var ngrams = function(w, lo, hi) {
    w = "<" + w + ">";
    var out = [];
    for(var n = lo; n <= hi; n++) {
      for(var i = 0; i + n <= w.length; i++) { out.push(w.substr(i, n)); }
    }
    return out;
  };

  // erf 近似 ( Abramowitz–Stegun 7.1.26, 誤差 < 1.5e-7 ), 供 exact GELU 使用
  var erf = function(x) {
    var s = x < 0 ? -1 : 1;
    x = Math.abs(x);
    var t = 1 / (1 + 0.3275911 * x);
    var y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return s * y;
  };
  var gelu = function(x) { return 0.5 * x * (1 + erf(x / Math.SQRT2)); };

  // y = W x + b, W 為 PyTorch 的 (out, in)
  var linear = function(W, b, x, nOut, nIn, act) {
    var y = new Float32Array(nOut);
    for(var o = 0; o < nOut; o++) {
      var s = b[o];
      var row = o * nIn;
      for(var i = 0; i < nIn; i++) { s += W[row + i] * x[i]; }
      y[o] = act ? act(s) : s;
    }
    return y;
  };

  var oklabToHex = function(L, a, b) {
    var l = Math.pow(L + 0.3963377774 * a + 0.2158037573 * b, 3);
    var m = Math.pow(L - 0.1055613458 * a - 0.0638541728 * b, 3);
    var s = Math.pow(L - 0.0894841775 * a - 1.2914855480 * b, 3);
    var rgb = [
      4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
      -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
      -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    ].map(function(c) {
      c = c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(Math.max(c, 0), 1 / 2.4) - 0.055;
      return ("0" + Math.round(Math.min(1, Math.max(0, c)) * 255).toString(16)).slice(-2);
    });
    return ("#" + rgb.join("")).toUpperCase();
  };

  var Model = function(meta, buf) {
    var self = this;
    var dv = new DataView(buf);
    this.cfg = meta.config;
    this.vocab = meta.vocab;
    this.index = {};
    meta.vocab.forEach(function(w, i) { self.index[w] = i; });
    this.w = {};
    meta.tensors.forEach(function(t) {
      var n = t.shape.reduce(function(a, b) { return a * b; }, 1);
      var a = new Float32Array(n);
      for(var i = 0; i < n; i++) { a[i] = halfToFloat(dv.getUint16(t.offset + i * 2, true)); }
      self.w[t.name] = a;
    });
  };

  Model.prototype.encode = function(text) {
    var self = this, ids = [];
    var nv = this.vocab.length, nb = this.cfg.buckets, ng = this.cfg.ngram;
    words(text).forEach(function(w) {
      if(self.index[w] != null) { ids.push(self.index[w]); }
      ngrams(w, ng[0], ng[1]).forEach(function(g) { ids.push(nv + fnv1a(g) % nb); });
    });
    return ids.length ? ids : [0];
  };

  Model.prototype.candidates = function(text) {
    var c = this.cfg, w = this.w, dim = c.dim, hid = c.hidden, K = c.heads;
    var ids = this.encode(text);
    var x = new Float32Array(dim);
    ids.forEach(function(id) { for(var i = 0; i < dim; i++) { x[i] += w["emb.weight"][id * dim + i]; } });
    for(var i = 0; i < dim; i++) { x[i] /= ids.length; }
    var h1 = linear(w["l1.weight"], w["l1.bias"], x, hid, dim, gelu);
    var h2 = linear(w["l2.weight"], w["l2.bias"], h1, hid, hid, gelu);
    var y = linear(w["out.weight"], w["out.bias"], h2, K * 15 + K, hid);
    var logits = Array.prototype.slice.call(y, K * 15);
    var mx = Math.max.apply(null, logits);
    var ex = logits.map(function(v) { return Math.exp(v - mx); });
    var sum = ex.reduce(function(a, b) { return a + b; }, 0);
    var out = [];
    var alpha = c.chroma_alpha == null ? 0 : c.chroma_alpha;
    for(var k = 0; k < K; k++) {
      var pal = [], chroma = 0;
      for(var j = 0; j < 5; j++) {
        var o = k * 15 + j * 3;
        var L = 1 / (1 + Math.exp(-y[o]));
        var a = 0.4 * Math.tanh(y[o + 1]), b = 0.4 * Math.tanh(y[o + 2]);
        chroma += Math.sqrt(a * a + b * b) / 5;
        pal.push(oklabToHex(L, a, b));
      }
      var prob = ex[k] / sum;
      // 選組分數 = 機率 × 彩度^alpha, 與 src/train.py 的 pick() 一致
      out.push({palette: pal, prob: prob, chroma: chroma, score: prob * Math.pow(Math.max(chroma, 1e-6), alpha)});
    }
    return out;
  };

  Model.prototype.generate = function(text, opt) {
    var cs = this.candidates(text);
    if(!(opt && opt.sample)) {
      return cs.reduce(function(a, b) { return b.score > a.score ? b : a; }).palette;
    }
    var r = Math.random(), acc = 0;
    for(var i = 0; i < cs.length; i++) {
      acc += cs[i].prob;
      if(r <= acc) { return cs[i].palette; }
    }
    return cs[cs.length - 1].palette;
  };

  var get = function(url, type) {
    return fetch(url).then(function(r) {
      if(!r.ok) { throw new Error(url + " " + r.status); }
      return r[type]();
    });
  };

  var load = function(base) {
    return Promise.all([get(base + ".json", "json"), get(base + ".bin", "arrayBuffer")])
      .then(function(res) { return new Model(res[0], res[1]); });
  };

  if(typeof module != "undefined" && module.exports) { module.exports = {load: load}; }
  if(typeof window != "undefined") { window.txt2pal = {load: load}; }
})();
