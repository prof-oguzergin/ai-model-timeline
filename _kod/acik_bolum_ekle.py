# -*- coding: utf-8 -*-
"""index.html'e 10. bolumu (Acik agirlikli modeller tablosu) bir kez ekler.
Veri ayrica _kod/acik_tablo_uret.py --yaz ile /*ACIK_VERI_BAS*/ isaretleri arasina gomulur.
Kullanim: python _kod/acik_bolum_ekle.py   (ikinci kez calistirilirsa durur)"""
import os, sys
sys.stdout.reconfigure(encoding='utf-8')
P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'index.html')
h = open(P, encoding='utf-8').read()
assert 'pane-open' not in h, 'bolum zaten var'


def bir(eski, yeni, say=1):
    global h
    assert h.count(eski) == say, (eski[:60], h.count(eski))
    h = h.replace(eski, yeni)


CSS = r'''  .open-ctrl {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; margin: 0 0 12px; font-size: 0.9rem; color: var(--text);
  }
  .open-ctrl label { display: inline-flex; align-items: center; gap: 6px; cursor: pointer; }
  .open-ctrl #open-count { color: var(--muted); }
  .open-wrap {
    width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch;
    border: 1px solid #30363d; border-radius: 10px; background: #0d1117;
  }
  .open-table {
    width: 100%; min-width: 1080px; border-collapse: collapse;
    font-size: 0.88rem; color: #c9d1d9; font-variant-numeric: tabular-nums;
  }
  .open-table th {
    position: sticky; top: 0; background: #161b22; color: #e6edf3;
    font-weight: 700; font-size: 0.8rem; text-align: right; padding: 10px 10px;
    border-bottom: 1px solid #30363d; cursor: pointer; user-select: none; white-space: nowrap;
  }
  .open-table th.l, .open-table td.l { text-align: left; }
  .open-table th:hover { color: #fbbf24; }
  .open-table th.on { color: #fbbf24; }
  .open-table td {
    padding: 7px 10px; border-bottom: 1px solid #21262d; text-align: right; white-space: nowrap;
  }
  .open-table tbody tr:hover { background: #161b22; }
  .open-table td.m { font-weight: 600; color: #f0f6fc; position: sticky; left: 0; background: #0d1117; }
  .open-table th.m { position: sticky; left: 0; z-index: 2; }
  .open-table tbody tr:hover td.m { background: #161b22; }
  .open-table .sir { color: #8b949e; }
  .open-table .yok { color: #6e7681; }
  .open-table .tag {
    display: inline-block; margin-left: 6px; padding: 1px 5px; border-radius: 4px;
    font-size: 0.68rem; font-weight: 700; color: #0d1117; background: #8b949e; vertical-align: 1px;
  }
  .open-table td.ii { font-weight: 700; color: #fbbf24; }
  .open-table td.ii51 { color: #d1d5db; }
  .open-table td.fit { color: #3fb950; }
  .open-note { margin: 12px 4px 0; font-size: 0.82rem; color: var(--muted); line-height: 1.55; }
'''
bir('  .desc {\n', CSS + '  .desc {\n')

bir('''  <button id="cat-vending" onclick="setCategory('vending')">Vending-Bench</button>\n''',
    '''  <button id="cat-vending" onclick="setCategory('vending')">Vending-Bench</button>\n'''
    '''  <button id="cat-open" onclick="setCategory('open')">Açık Modeller</button>\n''')

PANE = '''
  <div id="pane-open" class="pane">
    <h2 class="section-title"><span class="num">10</span><span id="sectitle-open"></span></h2>
    <p id="desc-open" class="desc"></p>
    <div class="timeline-container">
      <div class="open-ctrl">
        <label><input type="checkbox" id="open-fit" onchange="openSetFit(this.checked)"> <span id="open-fit-l"></span></label>
        <span id="open-count"></span>
      </div>
      <div class="open-wrap">
        <table class="open-table" id="open-table">
          <thead><tr id="open-head"></tr></thead>
          <tbody id="open-body"></tbody>
        </table>
      </div>
      <p id="open-note" class="open-note"></p>
      <div class="download-bar">
        <a href="https://artificialanalysis.ai/leaderboards/models" target="_blank">Kaynak: Artificial Analysis</a>
        <a href="https://huggingface.co/models" target="_blank">Hugging Face</a>
      </div>
    </div>
  </div>
</main>'''
bir('\n</main>', PANE)

bir('const ASSET_V = "20261219a";', 'const ASSET_V = "20261219b";')

TR = '''cat_vending: "Vending-Bench",
      cat_open: "Açık Modeller",
      desc_open: "<strong>Açık ağırlıklı modeller: boyut, bellek ve başarım.</strong> Ağırlıkları indirilip kendi donanımınızda çalıştırılabilen {n} model: Artificial Analysis Zekâ Endeksi'nde puanı olan, son 18 ayda çıkmış açık modeller, her birinin en iyi akıl yürütme ayarı tek satırda. Bellek sütunları yalnız ağırlıkların kapladığı yer: <strong>BF16 = parametre × 2 bayt</strong>, <strong>4 bit ≈ parametre × 0,55 bayt</strong> (0,5 bayt + %10 ek yük). Bağlam önbelleği (KV) ve çalışma ek yükü dahil değil; gerçek ihtiyaç daha yüksek. Endeks iki sürümde veriliyor: <strong>v5.0.2</strong> (17 Aralık 2026 görüntüsü, {n502} model) ve <strong>v5.1</strong> (19 Aralık 2026, {n51} model). Artificial Analysis bu hafta v5.1'e geçti ve şimdilik az sayıda açık modeli yeniden ölçtü; iki sürümün sayıları birbiriyle, Zekâ Endeksi bölümündeki v4.3 sayılarıyla da karşılaştırılamaz. Sütun başlığına tıklayınca tablo sıralanır.",
      open_cols: ["Model", "Şirket", "Çıkış", "Toplam param.", "Etkin param.", "BF16 bellek", "4 bit bellek", "AA v5.0.2", "AA v5.1", "Bağlam", "Lisans"],
      open_dense: "yoğun",
      open_fit: "Yalnız tek ekran kartına sığanlar (4 bit ≤ 24 GB)",
      open_count: "{k} / {n} model",
      open_mixed: "karışık",
      open_note: "<strong>Notlar.</strong> Toplam parametre depodaki bütün ağırlıkları sayar (gömme katmanları ve görsel kodlayıcı dahil); bu yüzden bazı modellerde addaki sayıdan büyüktür (K2 Horizon 7B: 9,0B). DeepSeek V4.1 Flash'ta 196B'lik Engram bellek tablosu, Qwen4 35B A3B ve Qwen3.8-Flash-Next'te n-gram gömme tablosu toplama dahil, MTP katmanları hariç. Etkin parametre, uzman karışımı (MoE) modellerde her belirteçte (token) çalışan kısımdır; DeepSeek V4.1 Flash için ön doldurma ve çözme aşamalarında 8B ve 16B. Model adının yanındaki FP8, MXFP8, MXFP4 etiketi ağırlıkların depoda o biçimde yayımlandığını gösterir; indirilen dosya BF16 sütunundan küçüktür (gpt-oss-120b MXFP4 ile 4 bit sütununa yakın). \\"karışık\\" etiketi birden çok düşük duyarlıklı biçimin bir arada kullanıldığını gösterir. Parametre ve lisans model kartından ya da Hugging Face kaydından; tarih, bağlam uzunluğu ve endeks Artificial Analysis'ten. Bulunamayan değer \\"-\\" ile gösterilir. Satır satır kaynak listesi depoda: _kod/acik_modeller_kaynak.json.",'''
EN = '''cat_vending: "Vending-Bench",
      cat_open: "Open Models",
      desc_open: "<strong>Open-weights models: size, memory and capability.</strong> {n} models whose weights you can download and run on your own hardware: open models released in the last 18 months that have an Artificial Analysis Intelligence Index score, one row per model at its best reasoning setting. Memory columns cover the weights only: <strong>BF16 = parameters × 2 bytes</strong>, <strong>4-bit ≈ parameters × 0.55 bytes</strong> (0.5 bytes + 10% overhead). KV cache and runtime overhead are not included, so real requirements are higher. The index is shown in two versions: <strong>v5.0.2</strong> (snapshot of 17 December 2026, {n502} models) and <strong>v5.1</strong> (19 December 2026, {n51} models). Artificial Analysis moved to v5.1 this week and has so far re-measured only a few open models; the two versions cannot be compared with each other, nor with the v4.3 figures in the Intelligence Index section. Click a column header to sort.",
      open_cols: ["Model", "Company", "Release", "Total params", "Active params", "BF16 memory", "4-bit memory", "AA v5.0.2", "AA v5.1", "Context", "License"],
      open_dense: "dense",
      open_fit: "Only models that fit one graphics card (4-bit ≤ 24 GB)",
      open_count: "{k} / {n} models",
      open_mixed: "mixed",
      open_note: "<strong>Notes.</strong> Total parameters count every stored weight (embedding layers and vision encoder included), so some models exceed the number in their name (K2 Horizon 7B: 9.0B). DeepSeek V4.1 Flash includes its 196B Engram memory table, Qwen4 35B A3B and Qwen3.8-Flash-Next include their n-gram embedding tables; MTP layers are excluded. Active parameters are the part of a mixture-of-experts (MoE) model that runs for each token; for DeepSeek V4.1 Flash, 8B in prefill and 16B in decode. An FP8, MXFP8 or MXFP4 tag next to a name means the weights are published in that format, so the download is smaller than the BF16 column (gpt-oss-120b in MXFP4 is close to the 4-bit column). A \\"mixed\\" tag means several low-precision formats are combined. Parameters and licenses come from the model card or the Hugging Face record; release date, context length and index from Artificial Analysis. Missing values are shown as \\"-\\". A row-by-row source list is in the repository: _kod/acik_modeller_kaynak.json.",'''
i1 = h.index('cat_vending: "Vending-Bench",')
i2 = h.index('cat_vending: "Vending-Bench",', i1 + 10)
assert h.count('cat_vending: "Vending-Bench",') == 2
L0 = len('cat_vending: "Vending-Bench",')
h = h[:i1] + TR + h[i1 + L0:i2] + EN + h[i2 + L0:]
# EN etiketi TR'den sonra mi? labels.tr once geliyor, dogrula
assert h.index('cat_open: "Açık Modeller"') < h.index('cat_open: "Open Models"')

bir('    document.getElementById("cat-vending").textContent = L.cat_vending;\n',
    '    document.getElementById("cat-vending").textContent = L.cat_vending;\n'
    '    document.getElementById("cat-open").textContent = L.cat_open;\n')
bir('    document.getElementById("sectitle-vending").textContent = L.cat_vending;\n',
    '    document.getElementById("sectitle-vending").textContent = L.cat_vending;\n'
    '    document.getElementById("sectitle-open").textContent = L.cat_open;\n'
    '    if (window._openRender) window._openRender();\n')

JS = r'''  // ==========================================================================
  // ACIK AGIRLIKLI MODELLER TABLOSU (bolum 10)
  // Veri: _kod/acik_tablo_uret.py --yaz uretir; elle duzenleme.
  // Alanlar: ad, sirket, tarih, toplam(B), etkin(B|"8/16"|null=yogun), bf16 GB, 4bit GB,
  //          AA v5.0.2, AA v5.1, baglam (belirtec), lisans, yayim bicimi, dipnot
  // ==========================================================================
  /*ACIK_VERI_BAS*/var openData = [];/*ACIK_VERI_SON*/
  var openSort = { k: 7, d: -1 }, openFit = false;
  function openNum(x, dec) {
    var tr = state.lang === "tr";
    var s = x.toLocaleString(tr ? "tr-TR" : "en-US", { minimumFractionDigits: dec, maximumFractionDigits: dec });
    return s;
  }
  function openPar(p) {
    if (p == null) return null;
    if (p >= 1000) return openNum(p / 1000, (p % 1000 === 0) ? 1 : 2).replace(/[.,]?0+$/, "") + "T";
    return openNum(p, p < 100 ? 2 : 1).replace(/([.,]\d*?)0+$/, "$1").replace(/[.,]$/, "") + "B";
  }
  function openGB(g) {
    if (g == null) return null;
    return openNum(g, g < 100 ? 1 : 0) + " GB";
  }
  function openCtx(t) {
    if (t == null) return null;
    if (t % 1048576 === 0) return (t / 1048576) + "M";
    if (t >= 1000000) return openNum(Math.round(t / 100000) / 10, 1).replace(/[.,]0$/, "") + "M";
    if (t % 1024 === 0) return (t / 1024) + "K";
    return Math.round(t / 1000) + "K";
  }
  function openKey(r, k) {
    if (k === 4) { // etkin: yogun modelde toplam, "8/16" icin ilk sayi
      if (r[4] == null) return r[3];
      return typeof r[4] === "string" ? parseFloat(r[4]) : r[4];
    }
    return r[k];
  }
  function openSetFit(v) { openFit = !!v; openRender(); }
  function openRender() {
    var L = labels[state.lang];
    var head = document.getElementById("open-head");
    var body = document.getElementById("open-body");
    if (!head || !body || !openData.length) return;
    var n = openData.length;
    var n502 = openData.filter(function (r) { return r[7] != null; }).length;
    var n51 = openData.filter(function (r) { return r[8] != null; }).length;
    document.getElementById("desc-open").innerHTML = L.desc_open.replace("{n}", n).replace("{n502}", n502).replace("{n51}", n51);
    document.getElementById("open-note").innerHTML = L.open_note;
    document.getElementById("open-fit-l").textContent = L.open_fit;
    var cols = L.open_cols, sinif = ["l m", "l", "l", "", "", "", "", "", "", "", "l"];
    var hh = "";
    for (var i = 0; i < cols.length; i++) {
      var ok = openSort.k === i ? (openSort.d < 0 ? " \u25BC" : " \u25B2") : "";
      hh += '<th class="' + sinif[i] + (openSort.k === i ? " on" : "") + '" data-k="' + i + '">' + cols[i] + ok + "</th>";
    }
    head.innerHTML = hh;
    var ths = head.querySelectorAll("th");
    for (var j = 0; j < ths.length; j++) {
      ths[j].onclick = function () {
        var k = +this.getAttribute("data-k");
        if (openSort.k === k) openSort.d = -openSort.d;
        else { openSort.k = k; openSort.d = (k <= 2 || k === 10) ? 1 : -1; }
        openRender();
      };
    }
    var rows = openData.filter(function (r) { return !openFit || (r[6] != null && r[6] <= 24); });
    rows.sort(function (a, b) {
      var x = openKey(a, openSort.k), y = openKey(b, openSort.k);
      if (x == null && y == null) return 0;
      if (x == null) return 1;
      if (y == null) return -1;
      if (typeof x === "string") return openSort.d * x.localeCompare(y);
      return openSort.d * (x - y);
    });
    var yok = '<span class="yok">-</span>';
    var hb = "";
    rows.forEach(function (r) {
      var tag = r[11] ? '<span class="tag">' + (r[11] === "karisik" ? L.open_mixed : r[11]) + "</span>" : "";
      var etk = r[4] == null ? '<span class="sir">' + L.open_dense + "</span>" : (typeof r[4] === "string" ? r[4] + "B" : openPar(r[4]));
      hb += "<tr>" +
        '<td class="l m">' + r[0] + tag + "</td>" +
        '<td class="l sir">' + r[1] + "</td>" +
        '<td class="l">' + (r[2] || yok) + "</td>" +
        "<td>" + (openPar(r[3]) || yok) + "</td>" +
        "<td>" + etk + "</td>" +
        "<td>" + (openGB(r[5]) || yok) + "</td>" +
        '<td class="' + (r[6] != null && r[6] <= 24 ? "fit" : "") + '">' + (openGB(r[6]) || yok) + "</td>" +
        '<td class="ii">' + (r[7] != null ? openNum(r[7], 1) : yok) + "</td>" +
        '<td class="ii51">' + (r[8] != null ? openNum(r[8], 1) : yok) + "</td>" +
        "<td>" + (openCtx(r[9]) || yok) + "</td>" +
        '<td class="l">' + (r[10] ? (state.lang === "tr" ? r[10] : r[10].replace("(özel)", "(custom)").replace("Değiştirilmiş MIT", "Modified MIT")) : yok) + "</td>" +
        "</tr>";
    });
    body.innerHTML = hb;
    document.getElementById("open-count").textContent = L.open_count.replace("{k}", rows.length).replace("{n}", n);
  }
  window._openRender = openRender;

  // Initial render
  applyLang();
'''
bir('  // Initial render\n  applyLang();\n', JS)

bir('''    var cats=["llm","image","video","hardware","compare","vending"];
    if(cats.indexOf(h)<0) return;''', '''    var cats=["llm","image","video","hardware","compare","vending","open"];
    if(cats.indexOf(h)<0) return;''')

open(P, 'w', encoding='utf-8', newline='').write(h)
print('tamam')
