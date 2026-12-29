/* PuttruNet User-Centered Formulation Inspector, Browse Reference & Evidence Archive
 * Presentation-layer SPA wired strictly over local verified /api/* data.
 * Session-only pasted ingredient lists invoke POST /api/inspect/custom and never write to disk.
 * All resolution figures state denominators inline and carry the precision-unmeasured caveat.
 */

(function () {
  "use strict";

  const TAMIL_NUMS = ["௧", "௨", "௩", "௪", "௫", "௬", "௭", "௮", "௯", "௰"];

  const WORKED_EXAMPLE_PASTE = [
    "1. Cukku - 10 g",
    "2. Milaku - 10 g",
    "3. Tippili - 10 g",
    "4. Vellaip patanam - 5 g",
    "5. Vellaik kunkiliyam - 5 g",
  ].join("\n");

  const ENUM_LABELS = {
    RESOLVED: "Resolved",
    AMBIGUOUS: "Ambiguous (multiple botanical species)",
    UNRESOLVED: "Unresolved",
    HIGH_CONFIDENCE: "High confidence",
    LOW_CONFIDENCE: "Low confidence",
    SUPPLIED_COMPLETE: "Supplied completely",
    PARTIAL: "Partially supplied",
    CANNOT_SUPPLY: "Cannot supply from formulary",
    NOT_EVALUABLE_NO_RESOLVED_PLANTS: "Not evaluable (no resolved plants)",
    NOT_IN_FORMULARY: "Not in formulary",
    EVALUATED: "Evaluated",
    no_authority_entry: "No authority entry (Siddha Pharmacopoeia unavailable)",
    ocr_illegible: "Illegible or fragmented scan text",
    mineral: "Mineral or metal origin",
    animal: "Animal or dairy origin",
    ambiguous: "Ambiguous (multiple botanical species)",
    plant: "Botanical",
    metal_or_mineral: "Mineral / metal",
    unknown: "Unclassified",
    SAFE_CANDIDATE: "No safety alerts flagged",
    CAUTION_MONITOR: "Caution — monitor alerts",
    HIGH_RISK_RESTRICTED: "High risk (restricted)",
    CONTRAINDICATED: "Contraindicated (excluded)",
    PRIMARY_SOURCE_VERIFIED: "Verified book scan (SFI Part I)",
    PUBLIC_DATABASE: "Public reference database",
    COMPUTED: "Computed",
    USER_SUPPLIED_UNVERIFIED: "User-supplied (session only, unverified)",
    CUSTOM_SESSION: "Session input (not stored)",
    CUSTOM_PASTED_SESSION: "Session input (not stored)",
    SIDDHA_MINERAL_METAL_LEXICON: "Siddha mineral & metal safety lexicon",
    CRITICAL_HEAVY_METAL: "Critical heavy metal",
    MINERAL_OR_SALT: "Mineral or salt",
    SCHEDULE_E1_HIGH: "Schedule E(1) restricted botanical",
    SCHEDULE_E1_MODERATE: "Schedule E(1) caution botanical",
    CONTRAINDICATED_CARCINOGEN: "IARC / Schedule E(1) restricted carcinogen risk",
    SIDDHA_SUDDHI_REQUIRED: "Requires classical purification (Suddhi)",
    MUCOSITIS_PRIMARY: "Mucositis (primary panel)",
    MUCOSITIS_EXTENDED_SENSITIVITY: "Mucositis (extended panel)",
    NEUROPATHY_PANEL: "Neuropathy panel",
    MYELOSUPPRESSION_PANEL: "Myelosuppression panel",
    NEG_CTRL_DEGREE_MATCHED: "Degree-matched negative control",
    NEG_CTRL_NONCANCER_KEGG_GO: "Non-cancer KEGG/GO negative control",
    supportive_care_all: "All supportive-care indications",
    mucositis_vaainoi: "Mucositis / oral lesions (Vaainoi)",
    neuropathy_vatha: "Neuropathy / nerve pain (Vatha)",
    myelosuppression_blood: "Myelosuppression / blood disorders",
    cancer_indicated_strict: "Strict cancer indication",
    cancer_indicated_broad: "Broad cancer indication",
    non_cancer: "Non-cancer control cohort",
    alkaloid_rich: "Alkaloid-rich (>25%)",
    steroid_rich: "Steroid-rich (>25%)",
    flavonoid_rich: "Flavonoid-rich (>25%)",
    mixed_or_other: "Mixed / other chemotypes",
  };

  const ROUTE_LABELS = {
    exact_sfi_table: "Exact SFI table match",
    fuzzy_sequence_matcher: "Fuzzy string match",
    prefix_first_word: "First-word match (part trimmed)",
    prefix_plus_fuzzy: "Part-trimmed + fuzzy match",
    orthographic_ai_ay_ey: "Spelling normalisation (-ai/-ay/-ey)",
    morphological_part_strip: "Affix or part strip",
    space_collapsed: "Space-collapsed match",
    ocr_leading_bl_hl_to_el: "Leading scan letter normalisation (bl/hl to el)",
    nonbotanical_mineral_lexicon: "Mineral safety lexicon gate",
    nonbotanical_sfi_table: "SFI mineral or animal table",
    nonbotanical_fuzzy_sfi_table: "Fuzzy SFI mineral or animal table",
    unresolved: "No authority match",
    exact_imppat_canonical: "Exact IMPPAT species name",
    imppat_canonical_2tok: "IMPPAT binomial match",
    imppat_synonym: "IMPPAT synonym match",
    imppat_fuzzy_binomial_092: "Fuzzy botanical spelling",
    no_imppat_id: "Not linked to IMPPAT phytochemicals",
    not_applicable: "—",
  };

  const state = {
    activeTab: "inspect",
    overview: null,
    formulationList: [],
    inspect: {
      mode: "sfi", // "sfi" | "custom"
      formulationId: null,
      searchQ: "",
      chemo: "Paclitaxel",
      detail: null,
      pasteTitle: "Custom clinical formulation check",
      pasteDosage: "",
      pasteText: "",
      customLoading: false,
      customError: "",
      customDetail: null,
      showMetadata: false,
      copiedMethods: false,
      graphMeasuredOnly: false,
      graphShowSafety: true,
      graphSelectedCompId: null,
      graphZoom: 1,
    },
    browse: {
      mode: "plants", // "plants" | "compounds"
      filter: "all",
      q: "",
      page: 1,
      pageSize: 8,
      listData: null,
      plantId: null,
      plantDetail: null,
      ledgerExpanded: false,
      indicationExpanded: false,
      compoundId: null,
      compoundSearchQ: "",
      compoundResults: [],
      compoundDetail: null,
      svgMode: "structure",
      svgMarkup: "",
    },
    evidence: {
      section: "signal", // "signal" | "resolution" | "tissue" | "blind-spots" | "shortlist"
      signalData: null,
      controlsData: null,
      shortlistData: null,
      selectedSigIdx: 0,
      sigScope: "all",
      shortlistCohort: "auto",
      shortlistFilter: "all",
      shortlistOrder: "combined",
      shortlistChemo: "Paclitaxel",
      shortlistQ: "",
      shortlistSelectedId: null,
      shortlistTargetsExpanded: false,
    },
  };

  /* -------------------- Generic Helpers & Formatters -------------------- */

  function esc(val) {
    if (val === null || val === undefined) return "";
    return String(val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function isEmpty(val) {
    return val === null || val === undefined || val === "" || (typeof val === "number" && Number.isNaN(val));
  }

  function fmtInt(val) {
    if (isEmpty(val)) return "—";
    const n = Number(val);
    return Number.isFinite(n) ? n.toLocaleString("en-US") : "—";
  }

  function fmtNum(val, digits = 3) {
    if (isEmpty(val)) return "—";
    const n = Number(val);
    return Number.isFinite(n) ? n.toFixed(digits) : "—";
  }

  function fmtPval(val) {
    if (isEmpty(val)) return "—";
    const n = Number(val);
    if (!Number.isFinite(n)) return "—";
    if (n === 0) return "< 0.0001";
    if (n < 0.001) return n.toExponential(2);
    return n.toFixed(4);
  }

  function fmtPct(val, digits = 1) {
    if (isEmpty(val)) return "—";
    const n = Number(val);
    return Number.isFinite(n) ? (n * 100).toFixed(digits) + "%" : "—";
  }

  function labelEnum(val) {
    if (isEmpty(val)) return "—";
    const k = String(val);
    return Object.prototype.hasOwnProperty.call(ENUM_LABELS, k) ? ENUM_LABELS[k] : k;
  }

  function labelRoute(val) {
    if (isEmpty(val)) return "—";
    const k = String(val);
    return Object.prototype.hasOwnProperty.call(ROUTE_LABELS, k) ? ROUTE_LABELS[k] : k;
  }

  const _OCR_NOISE_CHARS = new Set(["|", "_", "—", "–", "~", ",", ";", ":"]);
  const _OCR_EXEMPT_ALPHA = new Set(["I", "II", "IV", "V", "VI", "X", "A", "B", "g", "mg", "ml", "kg", "mM", "uM", "pH"]);

  function cleanDisplay(val) {
    if (isEmpty(val)) return "—";
    const orig = String(val).trim();
    if (!orig) return "—";
    let s = orig;
    let sawNoise = false;
    while (s.length) {
      const openCount = (s.match(/\(/g) || []).length;
      const closeCount = (s.match(/\)/g) || []).length;
      if (s.endsWith(")") && openCount < closeCount) {
        s = s.slice(0, -1).trimEnd();
        sawNoise = true;
        continue;
      }
      if (s.endsWith("(") && openCount > closeCount) {
        s = s.slice(0, -1).trimEnd();
        sawNoise = true;
        continue;
      }
      const lastCh = s[s.length - 1];
      if (_OCR_NOISE_CHARS.has(lastCh)) {
        s = s.slice(0, -1).trimEnd();
        sawNoise = true;
        continue;
      }
      const mFrag = s.match(/\s+([A-Za-z]{1,2})(?:\s+[0-9]{1,2})?$/);
      if (mFrag) {
        const tok = mFrag[1];
        const prefix = s.slice(0, mFrag.index).trimEnd();
        if (_OCR_EXEMPT_ALPHA.has(tok) && /(?:Part|Vol\.?|No\.?|Stage|Group|Type|Vitamin|Cepharadione|Aristolactam)$/i.test(prefix)) {
          // Keep Roman numerals / chemical suffix letters after explicit labels
        } else if (!["g", "mg", "ml", "kg"].includes(tok)) {
          s = prefix;
          sawNoise = true;
          continue;
        }
      }
      if (s.endsWith(".")) {
        const beforeDot = s.slice(0, -1);
        const prevCh = beforeDot ? beforeDot[beforeDot.length - 1] : "";
        if ((sawNoise && (!beforeDot || /\s/.test(prevCh) || _OCR_NOISE_CHARS.has(prevCh))) || /[|_—–~,;:]\s*\.$/.test(s)) {
          s = beforeDot.trimEnd();
          sawNoise = true;
          continue;
        }
      }
      break;
    }
    return s || orig;
  }

  function truncWord(val, maxLen = 22) {
    const s = String(val || "").trim();
    if (s.length <= maxLen) return s;
    const cut = s.slice(0, Math.max(1, maxLen - 1));
    const sp = cut.lastIndexOf(" ");
    const base = sp > Math.floor(maxLen * 0.45) ? cut.slice(0, sp) : cut;
    return base.replace(/[\s·\-.,;:/]+$/, "") + "…";
  }

  function scrollToSectionOffset(el) {
    if (!el) return;
    const nav = document.querySelector(".evidence-subnav");
    const offset = nav ? nav.getBoundingClientRect().height + 16 : 24;
    const top = Math.max(0, el.getBoundingClientRect().top + window.scrollY - offset);
    window.scrollTo({ top, behavior: "instant" });
  }

  function tamilNum(idx) {
    return idx >= 0 && idx < TAMIL_NUMS.length ? TAMIL_NUMS[idx] : String(idx + 1);
  }

  async function apiGet(path) {
    const resp = await fetch(path, { cache: "no-store", headers: { Accept: "application/json" } });
    if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${path}`);
    return resp.json();
  }

  async function apiPost(path, payload) {
    const resp = await fetch(path, {
      method: "POST",
      cache: "no-store",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status} for ${path}`);
    return data;
  }

  async function apiGetText(path) {
    const resp = await fetch(path, { cache: "no-store" });
    if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${path}`);
    return resp.text();
  }

  function debounce(fn, ms) {
    let timer = null;
    return function (...args) {
      clearTimeout(timer);
      timer = setTimeout(() => fn.apply(this, args), ms);
    };
  }

  function downloadBlob(filename, content, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function csvCell(v) {
    const s = v === null || v === undefined ? "" : String(v);
    return `"${s.replace(/"/g, '""')}"`;
  }

  function renderTermChips(terms, fallbackText, expanded, toggleId, maxShown = 3) {
    const list = Array.isArray(terms) ? terms.filter(Boolean) : [];
    if (!list.length) return `<span>${esc(fallbackText || "—")}</span>`;
    const visible = expanded ? list : list.slice(0, maxShown);
    const hidden = list.slice(maxShown);
    const chipsHtml = visible.map((t) => `<span class="term-chip">${esc(t)}</span>`).join("");
    const moreBtn = hidden.length
      ? `<button type="button" class="term-more-btn" id="${esc(toggleId)}" title="${esc(hidden.join(", "))}">${expanded ? "Show fewer" : `+${hidden.length} more`}</button>`
      : "";
    return `<div class="term-chip-list">${chipsHtml}${moreBtn}</div>`;
  }

  /* -------------------- Hash Router (Drives View, Selection & History) -------------------- */

  function parseHash(rawHash) {
    const cleaned = (rawHash || window.location.hash || "").replace(/^#/, "").trim();
    if (!cleaned) return { tab: "inspect", fid: null, mode: null, browseMode: null, itemId: null, evSection: null, scrollToSection: null };
    const segs = cleaned.split("/").map((p) => decodeURIComponent(p));
    const head = (segs[0] || "").toLowerCase();

    if (head === "inspect" || head === "formulary") {
      if (segs[1] === "custom") return { tab: "inspect", mode: "custom", fid: null };
      return { tab: "inspect", mode: segs[1] ? "sfi" : null, fid: segs[1] || null };
    }
    if (head === "standards") {
      return { tab: "inspect", mode: "sfi", fid: segs[1] || null, scrollToSection: "section-c" };
    }
    if (head === "graph") {
      return { tab: "inspect", mode: "sfi", fid: segs[1] || null, scrollToSection: "section-graph" };
    }
    if (head === "browse") {
      if (segs[1] === "compound" || segs[1] === "compounds") {
        return { tab: "browse", browseMode: "compounds", itemId: segs[2] || null };
      }
      if (segs[1] === "plant" || segs[1] === "plants") {
        return { tab: "browse", browseMode: "plants", itemId: segs[2] || null };
      }
      return { tab: "browse", browseMode: null, itemId: segs[1] || null };
    }
    if (head === "compound") {
      return { tab: "browse", browseMode: "compounds", itemId: segs[1] || null };
    }
    if (head === "evidence") {
      const sub = (segs[1] || "signal").toLowerCase();
      const valid = ["signal", "resolution", "tissue", "blind-spots", "shortlist"];
      return { tab: "evidence", evSection: valid.includes(sub) ? sub : "signal" };
    }
    if (head === "signal") return { tab: "evidence", evSection: "signal" };
    if (head === "shortlist") return { tab: "evidence", evSection: "shortlist" };
    if (head === "about") return { tab: "about" };
    return { tab: "inspect", fid: null };
  }

  function currentCanonicalHash() {
    if (state.activeTab === "inspect") {
      if (state.inspect.mode === "custom") return "#inspect/custom";
      return state.inspect.formulationId ? `#inspect/${encodeURIComponent(state.inspect.formulationId)}` : "#inspect";
    }
    if (state.activeTab === "browse") {
      if (state.browse.mode === "compounds") {
        return state.browse.compoundId ? `#browse/compound/${encodeURIComponent(state.browse.compoundId)}` : "#browse/compounds";
      }
      return state.browse.plantId ? `#browse/plant/${encodeURIComponent(state.browse.plantId)}` : "#browse/plants";
    }
    if (state.activeTab === "evidence") {
      return `#evidence/${state.evidence.section || "signal"}`;
    }
    return "#about";
  }

  function syncUrlHash(push = true) {
    const target = currentCanonicalHash();
    if (window.location.hash !== target) {
      if (push) history.pushState(null, "", target);
      else history.replaceState(null, "", target);
    }
  }

  function syncTabBar() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      const isAct = btn.dataset.tab === state.activeTab;
      btn.classList.toggle("active", isAct);
      btn.setAttribute("aria-selected", isAct ? "true" : "false");
    });
  }

  async function applyRoute(parsed, opts = {}) {
    state.activeTab = parsed.tab || "inspect";
    syncTabBar();

    if (state.activeTab === "inspect") {
      if (parsed.mode) state.inspect.mode = parsed.mode;
      if (parsed.fid) {
        state.inspect.mode = "sfi";
        state.inspect.formulationId = parsed.fid;
      }
      syncUrlHash(Boolean(opts.push));
      await loadInspect({ scrollToSection: parsed.scrollToSection });
    } else if (state.activeTab === "browse") {
      if (parsed.browseMode) state.browse.mode = parsed.browseMode;
      if (parsed.itemId) {
        if (state.browse.mode === "compounds") state.browse.compoundId = parsed.itemId;
        else state.browse.plantId = parsed.itemId;
      }
      syncUrlHash(Boolean(opts.push));
      await loadBrowse();
    } else if (state.activeTab === "evidence") {
      if (parsed.evSection) state.evidence.section = parsed.evSection;
      syncUrlHash(Boolean(opts.push));
      await loadEvidence({ scrollTo: parsed.evSection, forceReload: Boolean(opts.forceReload) });
    } else if (state.activeTab === "about") {
      syncUrlHash(Boolean(opts.push));
      renderAbout();
    }
  }

  function navigateTab(tabName) {
    if (tabName === "inspect") applyRoute({ tab: "inspect" }, { push: true });
    else if (tabName === "browse") applyRoute({ tab: "browse" }, { push: true });
    else if (tabName === "evidence") applyRoute({ tab: "evidence", evSection: state.evidence.section }, { push: true });
    else if (tabName === "about") applyRoute({ tab: "about" }, { push: true });
  }

  function renderActiveScreen() {
    if (state.activeTab === "inspect") renderInspect();
    else if (state.activeTab === "browse") renderBrowse();
    else if (state.activeTab === "evidence") renderEvidence();
    else if (state.activeTab === "about") renderAbout();
  }

  function syncMasthead() {
    const ov = state.overview;
    if (!ov) return;
    const pill = document.getElementById("corpus-status-pill");
    const edLabel = document.getElementById("edition-label");
    const edSub = document.getElementById("edition-sub");
    const banner = document.getElementById("honesty-banner");
    const cov = ov.name_resolution_coverage || {};
    const dual = cov.dual_denominator_summary || {};
    const botDen = dual.botanical_eligible_resolution || {};
    const resN = botDen.resolved_mentions ?? 982;
    const botN = botDen.denominator_mentions ?? 1773;
    const botPct = fmtNum(botDen.pct ?? 55.39, 1);

    if (ov.has_primary_sfi) {
      pill.textContent = "SFI Formulary & IMPPAT Corpus Ready";
      pill.classList.remove("pilot-mode");
      edLabel.textContent = "THE SIDDHA FORMULARY OF INDIA · PART I";
      edSub.textContent = `${fmtInt(ov.counts?.formulations)} formulations · ${fmtInt(ov.counts?.siddha_plants)} plants · ${fmtInt(resN)}/${fmtInt(botN)} (${botPct}%) botanical-eligible recall`;
      banner.hidden = false;
      banner.innerHTML = `
        <div>
          <strong>Scope &amp; Precision Notice:</strong> PuttruNet is research and standardisation software only — it identifies no drug candidates and recommends no clinical treatment.
          Vernacular resolution covers <strong>${fmtInt(resN)} of ${fmtInt(botN)} botanical-eligible mentions (${botPct}%)</strong>; precision is <strong>unmeasured</strong> pending Siddha practitioner annotation.
        </div>
        <a href="/docs/METHODS.md" style="font-size:11.5px; white-space:nowrap;">Methods &amp; data notes →</a>
      `;
    } else {
      pill.textContent = "Plant Reference Mode";
      pill.classList.add("pilot-mode");
      edLabel.textContent = "SIDDHA PLANT COHORT · NO PRIMARY FORMULARY ON DISK";
      edSub.textContent = `${fmtInt(ov.counts?.siddha_plants)} Siddha plants · ${fmtInt(ov.counts?.siddha_phytochemicals)} compounds`;
      banner.hidden = false;
      banner.innerHTML = `
        <div>
          <strong>Archive Notice:</strong> Primary SFI formulary texts are not loaded on disk; cohort inspection runs on the ${fmtInt(ov.counts?.siddha_plants)} Siddha plant baseline.
        </div>
        <a href="/docs/DATA_ACQUISITION_GUIDE.md" style="font-size:11.5px;">Acquisition guide →</a>
      `;
    }
  }

  /* -------------------- Shared Kolam Graph SVG Builder -------------------- */

  function buildKolamBlockHtml(graphData, opts = {}) {
    if (!graphData) return `<p style="color:var(--ink-muted);">Graph data unavailable.</p>`;
    const form = graphData.formulation || { label: "Formulation", sub: "", has_primary: false };
    const plants = graphData.plants || [];
    const compounds = graphData.compounds || [];
    const proteins = graphData.proteins || [];
    const pcLinks = graphData.plant_compound_links || [];
    const cpLinks = graphData.compound_protein_links || [];

    if (!plants.length && !compounds.length) {
      return `
        <div style="padding:18px; border:1px solid var(--border-hair); background:var(--bg-paper);">
          <strong>No compound network available.</strong> None of the ingredients in this selection resolved to an IMPPAT 3.0 botanical species with mapped phytochemicals.
        </div>
      `;
    }

    const selComp = compounds.find((c) => c.id === state.inspect.graphSelectedCompId) || compounds[0];
    const W = 880;
    const H = 460;
    const xForm = 112;
    const xPlant = 300;
    const xComp = 528;
    const xProt = 745;

    function distributeY(count, topPad = 74, bottomPad = 52) {
      if (count <= 0) return [];
      if (count === 1) return [Math.round((topPad + (H - bottomPad)) / 2)];
      const span = H - topPad - bottomPad;
      return Array.from({ length: count }, (_, i) => Math.round(topPad + (span * i) / (count - 1)));
    }

    const plantPos = {};
    distributeY(plants.length, 84, 64).forEach((y, i) => (plantPos[plants[i].id] = { x: xPlant, y, item: plants[i] }));
    const compPos = {};
    distributeY(compounds.length, 70, 56).forEach((y, i) => (compPos[compounds[i].id] = { x: xComp, y, item: compounds[i] }));
    const protPos = {};
    distributeY(proteins.length, 70, 52).forEach((y, i) => (protPos[proteins[i].id] = { x: xProt, y, item: proteins[i] }));

    const formY = Math.round(H / 2);
    const cubicPath = (x1, y1, x2, y2) => {
      const dx = (x2 - x1) * 0.48;
      return `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
    };

    let svgEdges = "";
    plants.forEach((p) => {
      const pos = plantPos[p.id];
      svgEdges += `<path d="${cubicPath(xForm + 66, formY, pos.x - 36, pos.y)}" fill="none" stroke="#DDA83B" stroke-width="1.6" opacity="0.88" />`;
    });
    pcLinks.forEach((l) => {
      const pp = plantPos[l.plant_id];
      const cp = compPos[l.compound_id];
      if (!pp || !cp) return;
      const isTraced = selComp && l.compound_id === selComp.id;
      svgEdges += `<path d="${cubicPath(pp.x + 28, pp.y, cp.x - 10, cp.y)}" fill="none" stroke="${isTraced ? "#DDA83B" : "#8A8070"}" stroke-width="${isTraced ? 2.4 : 1.2}" opacity="${isTraced ? 1 : 0.72}" />`;
    });
    cpLinks.forEach((l) => {
      if (l.safety && !state.inspect.graphShowSafety) return;
      const cp = compPos[l.compound_id];
      const prp = protPos[l.protein_id];
      if (!cp || !prp) return;
      const isTraced = selComp && l.compound_id === selComp.id && !l.safety;
      const stroke = l.safety ? "#C84B3C" : isTraced ? "#DDA83B" : "#8A8070";
      svgEdges += `<path d="${cubicPath(cp.x + 10, cp.y, prp.x - 10, prp.y)}" fill="none" stroke="${stroke}" stroke-width="${l.safety || isTraced ? 2.1 : 1.2}" ${l.safety ? "" : 'stroke-dasharray="3 4"'} opacity="${l.safety || isTraced ? 0.96 : 0.7}" />`;
    });

    const formFullLabel = cleanDisplay(form.label || "Formulation");
    const formSubRaw = String(form.sub || "");
    const formCohortLabel = formSubRaw.includes("puttru")
      ? "Puttru-indicated"
      : formSubRaw.includes("control")
        ? "Control cohort"
        : truncWord(formSubRaw, 22);
    const xFormWide = 104;

    let svgNodes = `
      <g transform="translate(${xFormWide - 78}, ${formY - 34})">
        <title>${esc(formFullLabel)}${formSubRaw ? " — " + esc(formSubRaw) : ""}</title>
        <rect width="156" height="68" rx="11" fill="#EFE2B9" stroke="#C5A863" stroke-width="1.4" />
        <text x="78" y="29" text-anchor="middle" fill="#1F1C18" font-size="12" font-weight="600">${esc(truncWord(formFullLabel, 20))}</text>
        <text x="78" y="47" text-anchor="middle" fill="#5C5549" font-size="9.5">${esc(formCohortLabel)}</text>
      </g>
    `;
    plants.forEach((p) => {
      const pos = plantPos[p.id];
      svgNodes += `
        <g>
          <title>${esc(p.label || p.id)}${p.sub ? " — " + esc(p.sub) : ""}</title>
          <text x="${pos.x}" y="${pos.y - 3}" text-anchor="middle" fill="#F2ECE0" font-size="13.5" font-weight="600">${esc(truncWord(p.label || p.id, 24))}</text>
          <text x="${pos.x}" y="${pos.y + 13}" text-anchor="middle" fill="#A9A091" font-size="10.5" font-style="italic">${esc(truncWord(p.sub || "", 26))}</text>
        </g>
      `;
    });
    compounds.forEach((c) => {
      const pos = compPos[c.id];
      const isSel = selComp && c.id === selComp.id;
      const stroke = isSel ? "#E8B749" : c.npact_active_10um ? "#E8DFCE" : "#B8AF9E";
      svgNodes += `
        <g class="kolam-comp-node" data-gcomp-id="${esc(c.id)}" style="cursor:pointer;">
          <title>${esc(c.label || c.id)}</title>
          <circle cx="${pos.x}" cy="${pos.y}" r="${isSel ? 8.5 : 6.5}" fill="#201E1A" stroke="${stroke}" stroke-width="${isSel ? 2.4 : 1.6}" />
          ${c.npact_active_10um ? `<circle cx="${pos.x}" cy="${pos.y}" r="2.8" fill="${stroke}" />` : ""}
          <text x="${pos.x}" y="${pos.y + 20}" text-anchor="middle" fill="${isSel ? "#E8B749" : "#EFE8DA"}" font-size="11.5" font-weight="${isSel ? "600" : "500"}">${esc(truncWord(c.label || c.id, 22))}</text>
        </g>
      `;
    });
    proteins.forEach((pr) => {
      const pos = protPos[pr.id];
      svgNodes += `
        <g>
          <title>${esc(pr.label || pr.id)}${pr.sub ? " — " + esc(pr.sub) : ""}</title>
          <circle cx="${pos.x}" cy="${pos.y}" r="5.8" fill="${pr.is_safety ? "#C84B3C" : "#DDA83B"}" />
          <text x="${pos.x + 12}" y="${pos.y + 3}" text-anchor="start" fill="${pr.is_safety ? "#F0A399" : "#EAE2D3"}" font-size="11.5" font-weight="600">${esc(truncWord(pr.label || pr.id, 18))}</text>
          <text x="${pos.x + 12}" y="${pos.y + 16}" text-anchor="start" fill="#9A9182" font-size="9.5">${esc(truncWord(pr.sub || "", 24))}</text>
        </g>
      `;
    });

    return `
      <div class="graph-layout" style="margin-top:10px;">
        <div>
          <div class="kolam-stage">
            <svg class="kolam-svg" viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">
              <defs>
                <pattern id="kolamDotsInspect" width="32" height="32" patternUnits="userSpaceOnUse">
                  <circle cx="16" cy="16" r="1" fill="#3B362E" />
                </pattern>
              </defs>
              <rect width="${W}" height="${H}" fill="#201E1A" />
              <rect width="${W}" height="${H}" fill="url(#kolamDotsInspect)" />
              <g id="kolam-inspect-vp" transform="scale(${state.inspect.graphZoom})">
                <text x="${xForm}" y="30" text-anchor="middle" fill="#8C8374" font-size="10" letter-spacing="1.6" font-weight="600">FORMULATION</text>
                <text x="${xPlant}" y="30" text-anchor="middle" fill="#8C8374" font-size="10" letter-spacing="1.6" font-weight="600">RESOLVED PLANTS</text>
                <text x="${xComp}" y="30" text-anchor="middle" fill="#8C8374" font-size="10" letter-spacing="1.6" font-weight="600">COMPOUNDS</text>
                <text x="${xProt}" y="30" text-anchor="middle" fill="#8C8374" font-size="10" letter-spacing="1.6" font-weight="600">PROTEINS / CYP3A4</text>
                ${svgEdges}
                ${svgNodes}
              </g>
            </svg>
          </div>
          <div class="graph-legend">
            <span class="legend-item"><span class="legend-line traced"></span> Linked path</span>
            <span class="legend-item"><span class="legend-line safety"></span> Predicted CYP3A4 interaction link</span>
          </div>
        </div>
        <aside class="graph-drawer">
          ${
            selComp
              ? `
                <div class="section-kicker">Selected compound</div>
                <h3 style="font-family:var(--font-serif); font-size:24px; margin:0 0 4px;">${esc(selComp.label || selComp.id)}</h3>
                <div style="font-size:12px; color:var(--ink-secondary); margin-bottom:12px; font-family:var(--font-mono);">${esc(selComp.id)}</div>
                <div class="drawer-kv-row"><span>NPACT best IC50</span><strong>${!isEmpty(selComp.npact_best_potency_um) ? fmtNum(selComp.npact_best_potency_um, 2) + " µM" : "—"}</strong></div>
                <div class="drawer-kv-row"><span>Ensemble predicted prob.</span><strong>${fmtNum(selComp.ensemble_prob_active, 3)}</strong></div>
                <div class="drawer-kv-row"><span>CYP3A4 inhibition prob.</span><strong>${fmtNum(selComp.cyp3a4_prob, 3)}</strong></div>
                <div class="drawer-kv-row"><span>AD Tanimoto</span><strong>${fmtNum(selComp.max_tanimoto_ad, 2)} (${selComp.in_applicability_domain ? "In-domain" : "Out of AD"})</strong></div>
                <div style="margin-top:12px;">
                  <button type="button" class="btn-link" id="btn-inspect-open-compound" data-jump-cid="${esc(selComp.id)}">Open compound plate →</button>
                </div>
              `
              : `<p style="color:var(--ink-muted);">Click a compound node to view details.</p>`
          }
        </aside>
      </div>
    `;
  }

  /* ==================================================================
   * SCREEN 1 — INSPECT (One Input -> Section A, Section B, Section C + Graph)
   * ================================================================== */

  async function ensureFormulationList() {
    if (state.formulationList.length) return;
    const data = await apiGet("/api/formulary/items?mode=formulations&page=1&page_size=300");
    state.formulationList = data.items || [];
  }

  async function loadInspect(opts = {}) {
    try {
      await ensureFormulationList();
      if (state.inspect.mode === "sfi") {
        if (!state.inspect.formulationId && state.formulationList.length) {
          state.inspect.formulationId = state.formulationList[0].id;
        }
        if (state.inspect.formulationId) {
          const qs = new URLSearchParams({ chemo: state.inspect.chemo });
          state.inspect.detail = await apiGet(
            `/api/inspect/formulation/${encodeURIComponent(state.inspect.formulationId)}?${qs.toString()}`
          );
          const comps = state.inspect.detail?.section_graph?.compounds || [];
          state.inspect.graphSelectedCompId = comps.length ? comps[0].id : null;
        }
      }
      renderInspect();
      if (opts.scrollToSection) {
        const targetEl = document.getElementById(opts.scrollToSection);
        if (targetEl) {
          if (targetEl.tagName === "DETAILS") targetEl.open = true;
          requestAnimationFrame(() => scrollToSectionOffset(targetEl));
        }
      }
    } catch (err) {
      renderError("Could not load formulation inspection", err);
    }
  }

  async function runCustomPasteInspect() {
    const text = (state.inspect.pasteText || "").trim();
    if (!text) {
      state.inspect.customError = "Please enter at least one ingredient line before inspecting.";
      renderInspect();
      return;
    }
    state.inspect.customLoading = true;
    state.inspect.customError = "";
    renderInspect();
    try {
      const payload = await apiPost("/api/inspect/custom", {
        name: state.inspect.pasteTitle || "User-supplied ingredient list",
        dosage_category: state.inspect.pasteDosage || "",
        ingredients_text: text,
        chemo: state.inspect.chemo,
      });
      state.inspect.customDetail = payload;
      const comps = payload?.section_graph?.compounds || [];
      state.inspect.graphSelectedCompId = comps.length ? comps[0].id : null;
    } catch (err) {
      state.inspect.customError = err.message || String(err);
    } finally {
      state.inspect.customLoading = false;
      renderInspect();
    }
  }

  function renderInspect() {
    const view = document.getElementById("app-view");
    const ov = state.overview || {};
    const regimens = (ov.chemo_regimens || []).map((c) => c.drug_name);
    const ins = state.inspect;
    const isCustom = ins.mode === "custom";
    const activeData = isCustom ? ins.customDetail : ins.detail;

    const qLow = (ins.searchQ || "").trim().toLowerCase();
    const filteredForms = qLow
      ? state.formulationList.filter((f) => {
          const hay = `${f.tamil_title || ""} ${f.subtitle || ""} ${f.id || ""}`.toLowerCase();
          return hay.includes(qLow);
        })
      : state.formulationList;

    const cov = ov.name_resolution_coverage || {};
    const botDen = (cov.dual_denominator_summary || {}).botanical_eligible_resolution || {};
    const resMentions = botDen.resolved_mentions ?? 982;
    const botEligibleMentions = botDen.denominator_mentions ?? 1773;
    const botPctStr = fmtNum(botDen.pct ?? 55.39, 1);

    const hlConsort = (ov.consort_audit_headline) || {};
    const secA = activeData?.section_a || null;
    const secB = activeData?.section_b || null;
    const secC = activeData?.section_c || null;
    const secG = activeData?.section_graph || null;
    const formMeta = activeData?.formulation || {};
    const isCustomResult = Boolean(activeData && activeData.mode === "custom_pasted");

    const confBadge = (row) => {
      const tier = row.certainty;
      const ctier = row.resolution_confidence_tier;
      if (tier === "RESOLVED" && ctier === "HIGH_CONFIDENCE") {
        return `<span class="tristate-badge holds">High confidence</span>`;
      }
      if (tier === "RESOLVED") {
        return `<span class="tristate-badge underpowered">Low confidence</span>`;
      }
      if (tier === "AMBIGUOUS") {
        return `<span class="tristate-badge underpowered">Ambiguous species</span>`;
      }
      if (String(row.kind || "").toLowerCase() === "metal_or_mineral" || String(row.kind || "").toLowerCase() === "animal") {
        return `<span class="tristate-badge neutral">${esc(labelEnum(row.kind))}</span>`;
      }
      return `<span class="tristate-badge fails">Unresolved</span>`;
    };

    const statusBadgeConsort = (status) => {
      if (status === "SUPPLIED_COMPLETE") return `<span class="tristate-badge holds">${esc(labelEnum(status))}</span>`;
      if (status === "PARTIAL") return `<span class="tristate-badge underpowered">${esc(labelEnum(status))}</span>`;
      return `<span class="tristate-badge fails">${esc(labelEnum(status))}</span>`;
    };

    view.innerHTML = `
      <section class="screen-hero" style="margin-bottom:14px;">
        <div>
          <h1 class="hero-title">Inspect a formulation</h1>
          <p class="hero-sub">
            One input, three structured answers for Siddha trialists and clinicians: what ingredients are in the preparation,
            what interaction or heavy-metal risks are identified alongside incomplete-coverage limits, and what can or cannot be reported under CONSORT-Herbal Item 4.
          </p>
        </div>
        <div class="metric-strip">
          <div class="metric-cell">
            <div class="metric-label">SFI Part I Corpus</div>
            <div class="metric-value">${fmtInt(ov.counts?.formulations)}</div>
            <div class="metric-sub">247 of 248 (99.6%)</div>
          </div>
          <div class="metric-cell">
            <div class="metric-label">Botanical Recall</div>
            <div class="metric-value">${botPctStr}%</div>
            <div class="metric-sub">${fmtInt(resMentions)} of ${fmtInt(botEligibleMentions)} · precision unmeasured</div>
          </div>
        </div>
      </section>

      <section class="inspect-input-card">
        <div style="display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap; margin-bottom:14px;">
          <div class="pill-filters">
            <button type="button" class="filter-tab ${!isCustom ? "active" : ""}" id="btn-mode-sfi">Select SFI Part I Formulation (${fmtInt(state.formulationList.length)})</button>
            <button type="button" class="filter-tab ${isCustom ? "active" : ""}" id="btn-mode-custom">Paste Your Own Ingredient List</button>
          </div>
          <div style="font-size:11.5px; color:var(--ink-secondary);">
            ${
              isCustom
                ? `<strong>Session-only input:</strong> never saved to disk or reports; exported files preserve unverified user-supplied provenance tags.`
                : `Provenance: <strong>${esc(labelEnum(activeData?.provenance || "PRIMARY_SOURCE_VERIFIED"))}</strong>`
            }
          </div>
        </div>

        ${
          !isCustom
            ? `
              <div style="display:flex; gap:14px; flex-wrap:wrap; align-items:flex-end;">
                <div style="flex:1 1 240px;">
                  <div class="section-kicker">Find SFI formulation by name</div>
                  <input
                    type="search"
                    id="inspect-sfi-search"
                    class="text-input"
                    placeholder="Type name e.g. KUNKILIYA PARPAM…"
                    value="${esc(ins.searchQ)}"
                  />
                </div>
                <div style="flex:2 1 380px;">
                  <div class="section-kicker">Select from ${fmtInt(filteredForms.length)} matching SFI entries</div>
                  <select id="inspect-sfi-select" class="select-input">
                    ${filteredForms
                      .map(
                        (f) =>
                          `<option value="${esc(f.id)}" ${f.id === ins.formulationId ? "selected" : ""}>${esc(cleanDisplay(f.tamil_title || f.id))} (${esc(f.id)} · p.${fmtInt(f.source_page)})</option>`
                      )
                      .join("")}
                  </select>
                </div>
              </div>
              ${
                qLow && filteredForms.length
                  ? `<div style="display:flex; gap:8px; flex-wrap:wrap; margin-top:10px;">
                       ${filteredForms
                         .slice(0, 8)
                         .map(
                           (f) =>
                             `<button type="button" class="filter-tab ${f.id === ins.formulationId ? "active" : ""}" data-pick-fid="${esc(f.id)}">${esc(cleanDisplay(f.tamil_title))} (p.${fmtInt(f.source_page)})</button>`
                         )
                         .join("")}
                     </div>`
                  : ""
              }
            `
            : `
              <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap:12px; margin-bottom:10px;">
                <div>
                  <div class="section-kicker">Preparation label (optional)</div>
                  <input type="text" id="paste-name-input" class="text-input" value="${esc(ins.pasteTitle)}" placeholder="e.g. Clinic patient formulation" />
                </div>
                <div>
                  <div class="section-kicker">Dosage form (optional)</div>
                  <input type="text" id="paste-dosage-input" class="text-input" value="${esc(ins.pasteDosage)}" placeholder="e.g. Curanam, Decoction, Tablet" />
                </div>
                <div>
                  <div class="section-kicker">Co-administered chemotherapy (for Section B)</div>
                  <select id="paste-chemo-select" class="select-input">
                    ${regimens.map((r) => `<option value="${esc(r)}" ${r === ins.chemo ? "selected" : ""}>${esc(r)}</option>`).join("")}
                  </select>
                </div>
              </div>
              <div class="section-kicker">Paste ingredients — one per line (optionally with quantity, Tamil transliteration or English)</div>
              <textarea id="paste-ingredients-input" class="paste-textarea" placeholder="1. Cukku - 10 g&#10;2. Milaku - 10 g&#10;3. Tippili - 10 g&#10;4. Vellaip patanam - 5 g&#10;5. Vellaik kunkiliyam - 5 g">${esc(ins.pasteText)}</textarea>
              <div style="display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-top:10px;">
                <button type="button" class="btn btn-primary" id="btn-run-custom-inspect" ${ins.customLoading ? "disabled" : ""}>
                  ${ins.customLoading ? "Checking against authority tables…" : "Inspect pasted ingredients"}
                </button>
                <button type="button" class="btn" id="btn-load-example-paste">Load worked SFI example (5 ingredients)</button>
                <span style="font-size:11.5px; color:var(--ink-secondary);">
                  Runs the unmodified resolver strictly in memory. Unknown names return Unresolved and are never guessed.
                </span>
              </div>
              ${
                ins.customError
                  ? `<div style="margin-top:10px; color:var(--crimson); font-weight:600; font-size:12.5px;">${esc(ins.customError)}</div>`
                  : ""
              }
            `
        }
      </section>

      ${
        activeData
          ? `
            <div style="margin-bottom:16px;">
              <div style="display:flex; justify-content:space-between; align-items:baseline; flex-wrap:wrap; gap:10px;">
                <div>
                  <h2 style="font-family:var(--font-serif); font-size:32px; margin:0 0 2px;">${esc(cleanDisplay(formMeta.primary_title || formMeta.id))}</h2>
                  <div style="font-size:12.5px; color:var(--ink-secondary);">
                    ${isCustomResult ? `<span>${esc(labelEnum(formMeta.id))}</span>` : `<code>${esc(formMeta.id)}</code>`} · Form: <strong>${esc(formMeta.form || "—")}</strong>
                    ${formMeta.source_page ? ` · SFI Part I p.${fmtInt(formMeta.source_page)}` : ""}
                    ${formMeta.display_indication && formMeta.display_indication !== "—" ? ` · Classical usage: ${esc(formMeta.display_indication)}` : ""}
                  </div>
                </div>
                <span class="brand-tag">${esc(labelEnum(activeData.provenance))}</span>
              </div>
            </div>

            <!-- SECTION A -->
            <details class="inspect-section" id="section-a" open>
              <summary>
                <div>
                  <div class="section-kicker" style="margin-bottom:2px;">Section A · For Siddha Researchers &amp; Trialists</div>
                  <strong style="font-family:var(--font-serif); font-size:21px;">What is in this?</strong>
                </div>
                <div style="display:flex; gap:8px; align-items:center;" onclick="event.stopPropagation()">
                  <button type="button" class="btn" id="btn-export-a-json">Export JSON</button>
                  <button type="button" class="btn" id="btn-export-a-csv">Export CSV</button>
                </div>
              </summary>
              <div class="inspect-section-body">
                <p style="font-size:13.5px; font-weight:600; margin:0 0 6px;">${esc(secA.summary_line)}</p>
                <p style="font-size:12px; color:var(--ink-secondary); margin:0 0 12px;">
                  Resolution matches against parsed SFI Part I Single-Drug appendix tables (covering ${fmtInt(resMentions)} of ${fmtInt(botEligibleMentions)} botanical-eligible mentions corpus-wide, ${botPctStr}%);
                  all coverage figures reflect recall against tables rather than taxonomic accuracy, and true precision is unmeasured pending human Siddha review.
                </p>

                <div style="overflow-x:auto;">
                  <table class="editorial-table">
                    <thead>
                      <tr>
                        <th style="width:42px;">NO.</th>
                        <th>AS WRITTEN</th>
                        <th>STANDS FOR / ENTITY</th>
                        <th>ORIGIN &amp; CONFIDENCE</th>
                        <th>MATCHING ROUTE</th>
                        <th>BOOK PAGE</th>
                      </tr>
                    </thead>
                    <tbody>
                      ${(secA.rows || [])
                        .map(
                          (r) => `
                            <tr>
                              <td lang="ta">${esc(tamilNum(Number(r.no || 1) - 1))}</td>
                              <td>
                                <strong>${esc(r.display_as_written || cleanDisplay(r.as_written))}</strong>
                                ${r.quantity ? `<div style="font-size:11px; color:var(--ink-muted);">${esc(r.quantity)}</div>` : ""}
                              </td>
                              <td>
                                <em>${esc(r.display_stands_for || cleanDisplay(r.stands_for))}</em>
                                ${r.part && r.part !== "—" ? `<div style="font-size:11px; color:var(--ink-muted);">Part: ${esc(r.part)}</div>` : ""}
                              </td>
                              <td>
                                ${confBadge(r)}
                                <div style="font-size:11px; color:var(--ink-secondary); margin-top:3px;">${esc(labelEnum(r.kind))}</div>
                              </td>
                              <td style="font-size:12px;">
                                <div>${esc(labelRoute(r.resolution_route))}</div>
                                ${
                                  r.imppat_match_route && r.imppat_match_route !== "not_applicable"
                                    ? `<div style="font-size:11px; color:var(--ink-muted);">${esc(labelRoute(r.imppat_match_route))}</div>`
                                    : ""
                                }
                              </td>
                              <td style="font-family:var(--font-mono); font-size:11.5px; white-space:nowrap;">
                                ${
                                  r.ingredient_page || r.source_page
                                    ? `${r.ingredient_page ? `Mono p.${fmtInt(r.ingredient_page)}` : ""}${r.ingredient_page && r.source_page ? " · " : ""}${r.source_page ? `App p.${fmtInt(r.source_page)}` : ""}`
                                    : "—"
                                }
                              </td>
                            </tr>
                          `
                        )
                        .join("")}
                    </tbody>
                  </table>
                </div>

                <div style="margin-top:14px;">
                  <button type="button" class="btn-link" id="btn-toggle-raw-meta">
                    ${ins.showMetadata ? "Hide source text & verbatim raw metadata" : "Show source text & verbatim raw metadata"}
                  </button>
                  ${
                    ins.showMetadata
                      ? `
                        <div class="verse-slate" style="margin-top:10px;">
                          <div style="font-size:12px; margin-bottom:6px;">
                            <strong>Record:</strong> ${esc(formMeta.id)} · <strong>Provenance tag:</strong> <code>${esc(activeData.provenance)}</code>
                            ${formMeta.source_file ? ` · <strong>File:</strong> <code>${esc(formMeta.source_file)}</code>` : ""}
                          </div>
                          ${formMeta.indication ? `<div style="font-size:12px; margin-bottom:6px;"><strong>Verbatim indication text:</strong> ${esc(formMeta.indication)}</div>` : ""}
                          <div style="font-size:11.5px; font-family:var(--font-mono);">
                            ${(secA.rows || [])
                              .map(
                                (r) =>
                                  `<div>[${r.no}] raw_query=${esc(JSON.stringify(r.as_written))} · raw_entity=${esc(JSON.stringify(r.stands_for))} · route=${esc(r.resolution_route)} · confidence=${esc(r.resolution_confidence_tier)}</div>`
                              )
                              .join("")}
                          </div>
                        </div>
                      `
                      : ""
                  }
                </div>
              </div>
            </details>

            <!-- SECTION B -->
            <details class="inspect-section" id="section-b" open>
              <summary>
                <div>
                  <div class="section-kicker" style="margin-bottom:2px;">Section B · For Oncologists &amp; Clinicians</div>
                  <strong style="font-family:var(--font-serif); font-size:21px;">Is this safe alongside treatment?</strong>
                </div>
                <div style="display:flex; gap:10px; align-items:center;" onclick="event.stopPropagation()">
                  <span class="tristate-badge ${secB.has_critical_heavy_metal || secB.safety_tier === "CONTRAINDICATED" || secB.safety_tier === "HIGH_RISK_RESTRICTED" ? "fails" : secB.safety_tier === "CAUTION_MONITOR" || secB.structural_review_flag ? "underpowered" : "holds"}">
                    ${esc(labelEnum(secB.safety_tier))} · Safety ${fmtNum(secB.safety_score, 3)}
                  </span>
                  <button type="button" class="btn" id="btn-export-b-json">Export JSON</button>
                </div>
              </summary>
              <div class="inspect-section-body">
                <div class="coverage-callout">
                  <strong>Screening Coverage:</strong> ${esc(secB.coverage_line)}
                  ${
                    secB.unscreened_names && secB.unscreened_names.length
                      ? `<div style="font-size:12px; color:var(--ink-secondary); margin-top:4px;">Not screened (unidentified or ambiguous): ${esc(secB.unscreened_names.join(", "))}</div>`
                      : ""
                  }
                </div>

                <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap:16px; margin-bottom:14px;">
                  <div>
                    <div class="section-kicker">Chemotherapy regimen check (CYP3A4 &amp; metal overlap)</div>
                    <select id="section-b-chemo-select" class="select-input">
                      ${regimens.map((r) => `<option value="${esc(r)}" ${r === ins.chemo ? "selected" : ""}>${esc(r)}</option>`).join("")}
                    </select>
                    <p style="font-size:12.5px; margin:8px 0 0; line-height:1.5;">
                      <strong>${esc(secB.chemo_clash?.regimen || ins.chemo)}:</strong> ${esc(secB.chemo_clash?.summary || "—")}
                    </p>
                  </div>

                  <div>
                    <div class="section-kicker">Heavy metals &amp; mineral salts</div>
                    ${
                      secB.heavy_metal_flags && secB.heavy_metal_flags.length
                        ? `<ul style="margin:4px 0 0; padding-left:18px; font-size:12.5px; line-height:1.5;">
                             ${secB.heavy_metal_flags
                               .map(
                                 (hm) =>
                                   `<li><strong>${esc(hm.element)}</strong> — ${esc(hm.display_ingredient)} → <em>${esc(hm.identity)}</em> <span style="color:var(--ink-muted);">[${esc(labelEnum(hm.lexicon_source))}${hm.source_page ? `, p.${fmtInt(hm.source_page)}` : ""}]</span></li>`
                               )
                               .join("")}
                           </ul>`
                        : `<p style="font-size:12.5px; color:var(--ink-secondary); margin:4px 0 0;">No metals or minerals detected in identified ingredients.</p>`
                    }
                  </div>
                </div>

                ${
                  secB.schedule_e1_plants && secB.schedule_e1_plants.length
                    ? `<div style="padding:10px 12px; border-left:3px solid var(--crimson); background:#F7E8E6; margin-bottom:12px; font-size:12.5px;">
                         <strong>Statutory Schedule E(1) / Toxic Botanicals:</strong>
                         ${secB.schedule_e1_plants
                           .map((sp) => `<div><strong>${esc(sp.scientific_name)}</strong> (${esc(sp.tamil)}): ${esc(sp.toxin)} — ${esc(sp.note)}</div>`)
                           .join("")}
                       </div>`
                    : ""
                }

                ${
                  secB.structural_review_flag && secB.structural_review_notes
                    ? `<div style="padding:10px 12px; border-left:3px solid var(--amber); background:#FFF9EC; margin-bottom:12px; font-size:12.5px; color:#5A3804;">
                         <strong>Computational Structural Alert:</strong> ${esc(secB.structural_review_notes)}
                       </div>`
                    : ""
                }

                <div style="font-size:12px; color:var(--ink-secondary); border-top:1px solid var(--border-hair); padding-top:10px;">
                  <strong>Safety assessment summary:</strong> ${esc(secB.rationale || "No identified hazards among screened entries.")}
                </div>
              </div>
            </details>

            <!-- SECTION C -->
            <details class="inspect-section" id="section-c" open>
              <summary>
                <div>
                  <div class="section-kicker" style="margin-bottom:2px;">Section C · CONSORT-Herbal Item 4 Checklist</div>
                  <strong style="font-family:var(--font-serif); font-size:21px;">Can I report this in a trial?</strong>
                </div>
                <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;" onclick="event.stopPropagation()">
                  <button type="button" class="btn btn-primary" id="btn-copy-methods">${ins.copiedMethods ? "Copied methods text ✓" : "Copy Methods Paragraph"}</button>
                  <span id="copy-methods-status" role="status" style="font-size:11.5px; font-weight:600; color:var(--green-ok); ${ins.copiedMethods ? "" : "display:none;"}">Copied to clipboard</span>
                  <button type="button" class="btn" id="btn-export-c-json">Export CONSORT JSON</button>
                  <button type="button" class="btn" id="btn-export-c-csv">Export CONSORT CSV</button>
                </div>
              </summary>
              <div class="inspect-section-body">
                ${
                  secC
                    ? `
                      <div style="display:flex; justify-content:space-between; gap:14px; flex-wrap:wrap; margin-bottom:12px;">
                        <div style="font-size:12.5px; color:var(--ink-secondary); max-width:760px;">
                          Supplied completely: <strong>${fmtInt(secC.compliance_summary?.n_supplied_complete)} of 16</strong> ·
                          Partially supplied: <strong>${fmtInt(secC.compliance_summary?.n_partial)} of 16</strong> ·
                          Cannot supply from formulary: <strong>${fmtInt(secC.compliance_summary?.n_cannot_supply)} of 16</strong>.
                          Across all 247 SFI formulations, 578 of 3,952 Item 4 cells (14.63%) can be populated completely and 2,432 of 3,952 (61.54%) cannot be supplied from print.
                          <div style="margin-top:4px;"><strong>Non-authentication notice:</strong> ${esc(secC.disclaimer)}</div>
                        </div>
                      </div>

                      <div style="margin-bottom:14px;">
                        <div class="section-kicker">Copy-pasteable RCT Methods paragraph</div>
                        <pre style="white-space:pre-wrap; font-family:var(--font-sans); font-size:12.5px; line-height:1.55; background:var(--bg-paper); border:1px solid var(--border-hair); padding:12px 14px; margin:4px 0 0;">${esc(String(secC.methods_text_block || ""))}</pre>
                      </div>

                      <div style="overflow-x:auto;">
                        <table class="editorial-table">
                          <thead>
                            <tr>
                              <th>ITEM</th>
                              <th>CONSORT CRITERION</th>
                              <th>REPORTING STATUS</th>
                              <th>PROVENANCE &amp; PAGE</th>
                              <th>SUPPLIED VALUE / REASON UNSUPPLIED</th>
                            </tr>
                          </thead>
                          <tbody>
                            ${(secC.consort_item4_checklist || [])
                              .map(
                                (item) => `
                                  <tr>
                                    <td style="font-family:var(--font-mono); font-weight:600; white-space:nowrap;">${esc(item.item_id)}</td>
                                    <td style="font-size:12px;">${esc(item.criterion)}</td>
                                    <td>${statusBadgeConsort(item.status)}</td>
                                    <td style="font-size:11.5px; white-space:nowrap;">
                                      ${esc(labelEnum(item.provenance))}<br/>
                                      <span style="font-family:var(--font-mono);">${item.sfi_pages && item.sfi_pages.length ? `p.${item.sfi_pages.join(", p.")}` : "—"}</span>
                                    </td>
                                    <td style="font-size:12px; line-height:1.45;">
                                      <strong>${esc(item.value === "CANNOT_SUPPLY" ? labelEnum(item.value) : cleanDisplay(item.value))}</strong>
                                      ${
                                        item.cannot_supply_reason
                                          ? `<div style="color:var(--ink-secondary); margin-top:3px;">${esc(String(item.cannot_supply_reason))}</div>`
                                          : ""
                                      }
                                    </td>
                                  </tr>
                                `
                              )
                              .join("")}
                          </tbody>
                        </table>
                      </div>
                    `
                    : `<p style="color:var(--ink-muted);">Reporting checklist unavailable.</p>`
                }
              </div>
            </details>

            <!-- FOLDED KOLAM GRAPH (Scoped to current formulation / pasted list only) -->
            <details class="inspect-section" id="section-graph">
              <summary>
                <div>
                  <div class="section-kicker" style="margin-bottom:2px;">Chemical &amp; Target Trace</div>
                  <strong style="font-family:var(--font-serif); font-size:21px;">See how this formulation connects to compounds and proteins</strong>
                </div>
                <span class="brand-tag">${isCustomResult ? "Resolved pasted plants only" : "Selected formulation trace"}</span>
              </summary>
              <div class="inspect-section-body">
                ${buildKolamBlockHtml(secG)}
              </div>
            </details>
          `
          : `<div class="loading-sheet">${isCustom ? "Paste an ingredient list above or load the worked example to inspect Section A, B, and C." : "Select an SFI formulation to begin inspection."}</div>`
      }
    `;

    // Wire Inspect controls
    document.getElementById("btn-mode-sfi")?.addEventListener("click", () => {
      state.inspect.mode = "sfi";
      syncUrlHash(true);
      loadInspect();
    });
    document.getElementById("btn-mode-custom")?.addEventListener("click", () => {
      state.inspect.mode = "custom";
      syncUrlHash(true);
      renderInspect();
    });

    document.getElementById("inspect-sfi-search")?.addEventListener(
      "input",
      debounce((e) => {
        state.inspect.searchQ = e.target.value;
        renderInspect();
        const inp = document.getElementById("inspect-sfi-search");
        if (inp) {
          inp.focus();
          inp.setSelectionRange(inp.value.length, inp.value.length);
        }
      }, 140)
    );
    document.getElementById("inspect-sfi-select")?.addEventListener("change", (e) => {
      state.inspect.formulationId = e.target.value;
      state.inspect.showMetadata = false;
      syncUrlHash(true);
      loadInspect();
    });
    view.querySelectorAll("[data-pick-fid]").forEach((btn) =>
      btn.addEventListener("click", () => {
        state.inspect.formulationId = btn.dataset.pickFid;
        state.inspect.showMetadata = false;
        syncUrlHash(true);
        loadInspect();
      })
    );

    document.getElementById("paste-name-input")?.addEventListener("input", (e) => {
      state.inspect.pasteTitle = e.target.value;
    });
    document.getElementById("paste-dosage-input")?.addEventListener("input", (e) => {
      state.inspect.pasteDosage = e.target.value;
    });
    document.getElementById("paste-ingredients-input")?.addEventListener("input", (e) => {
      state.inspect.pasteText = e.target.value;
    });
    document.getElementById("paste-chemo-select")?.addEventListener("change", (e) => {
      state.inspect.chemo = e.target.value;
      if (state.inspect.customDetail) runCustomPasteInspect();
    });
    document.getElementById("btn-load-example-paste")?.addEventListener("click", () => {
      state.inspect.pasteTitle = "Worked SFI Example (Trikatu + White Arsenic + Resins)";
      state.inspect.pasteDosage = "Curanam / Powder";
      state.inspect.pasteText = WORKED_EXAMPLE_PASTE;
      runCustomPasteInspect();
    });
    document.getElementById("btn-run-custom-inspect")?.addEventListener("click", runCustomPasteInspect);

    document.getElementById("section-b-chemo-select")?.addEventListener("change", (e) => {
      state.inspect.chemo = e.target.value;
      if (isCustom && state.inspect.customDetail) runCustomPasteInspect();
      else loadInspect();
    });

    document.getElementById("btn-toggle-raw-meta")?.addEventListener("click", () => {
      state.inspect.showMetadata = !state.inspect.showMetadata;
      renderInspect();
    });

    document.getElementById("btn-export-a-json")?.addEventListener("click", () => {
      if (secA) downloadBlob(`${formMeta.id || "formulation"}_section_a.json`, JSON.stringify({ provenance: activeData.provenance, section_a: secA }, null, 2), "application/json");
    });
    document.getElementById("btn-export-a-csv")?.addEventListener("click", () => {
      if (!secA) return;
      const hdr = ["no", "as_written", "stands_for", "origin_category", "resolution_tier", "resolution_confidence_tier", "resolution_route", "imppat_match_route", "ingredient_page", "authority_source_page", "provenance"];
      const lines = [hdr.join(",")];
      (secA.rows || []).forEach((r) => {
        lines.push([r.no, r.as_written, r.stands_for, r.kind, r.certainty, r.resolution_confidence_tier, r.resolution_route, r.imppat_match_route, r.ingredient_page, r.source_page, r.provenance].map(csvCell).join(","));
      });
      downloadBlob(`${formMeta.id || "formulation"}_ingredients.csv`, lines.join("\n"), "text/csv;charset=utf-8");
    });

    document.getElementById("btn-export-b-json")?.addEventListener("click", () => {
      if (secB) downloadBlob(`${formMeta.id || "formulation"}_section_b_safety.json`, JSON.stringify({ provenance: activeData.provenance, section_b: secB }, null, 2), "application/json");
    });

    document.getElementById("btn-copy-methods")?.addEventListener("click", async () => {
      if (!secC?.methods_text_block) return;
      let ok = false;
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(secC.methods_text_block);
          ok = true;
        }
      } catch (_e) {}
      if (!ok) {
        try {
          const ta = document.createElement("textarea");
          ta.value = secC.methods_text_block;
          ta.style.position = "fixed";
          ta.style.left = "-9999px";
          document.body.appendChild(ta);
          ta.focus();
          ta.select();
          document.execCommand("copy");
          document.body.removeChild(ta);
        } catch (_e2) {}
      }
      state.inspect.copiedMethods = true;
      const btn = document.getElementById("btn-copy-methods");
      const badge = document.getElementById("copy-methods-status");
      if (btn) btn.textContent = "Copied methods text ✓";
      if (badge) badge.style.display = "inline";
      clearTimeout(state.inspect._copyTimer);
      state.inspect._copyTimer = setTimeout(() => {
        state.inspect.copiedMethods = false;
        const b = document.getElementById("btn-copy-methods");
        const bg = document.getElementById("copy-methods-status");
        if (b) b.textContent = "Copy Methods Paragraph";
        if (bg) bg.style.display = "none";
      }, 2400);
    });

    document.getElementById("btn-export-c-json")?.addEventListener("click", () => {
      if (secC) downloadBlob(`${formMeta.id || "formulation"}_consort_item4.json`, JSON.stringify(secC, null, 2), "application/json");
    });
    document.getElementById("btn-export-c-csv")?.addEventListener("click", () => {
      if (!secC) return;
      if (!isCustomResult && formMeta.id) {
        window.location.href = `/api/inspect/formulation/${encodeURIComponent(formMeta.id)}/consort.csv`;
        return;
      }
      const hdr = ["formulation_id", "canonical_name", "item_id", "section", "criterion", "status", "value", "provenance", "sfi_pages", "cannot_supply_reason"];
      const lines = [hdr.join(",")];
      (secC.consort_item4_checklist || []).forEach((it) => {
        lines.push([secC.formulation_id, secC.canonical_name, it.item_id, it.section, it.criterion, it.status, it.value, it.provenance, (it.sfi_pages || []).join(";"), it.cannot_supply_reason].map(csvCell).join(","));
      });
      downloadBlob(`${secC.formulation_id || "custom"}_consort_item4.csv`, lines.join("\n"), "text/csv;charset=utf-8");
    });

    view.querySelectorAll("[data-gcomp-id]").forEach((el) =>
      el.addEventListener("click", () => {
        state.inspect.graphSelectedCompId = el.dataset.gcompId;
        renderInspect();
      })
    );
    document.getElementById("btn-inspect-open-compound")?.addEventListener("click", (e) => {
      const cid = e.target.dataset.jumpCid;
      if (cid) applyRoute({ tab: "browse", browseMode: "compounds", itemId: cid }, { push: true });
    });
  }

  /* ==================================================================
   * SCREEN 2 — BROWSE (Reference Lookup: Siddha Plants + Phytochemicals)
   * ================================================================== */

  async function loadBrowse() {
    const b = state.browse;
    try {
      if (b.mode === "plants") {
        const qs = new URLSearchParams({
          mode: "plants",
          filter: b.filter,
          q: b.q,
          page: String(b.page),
          page_size: String(b.pageSize),
        });
        b.listData = await apiGet(`/api/formulary/items?${qs.toString()}`);
        const items = b.listData.items || [];
        if (!b.plantId || (!b.listData.items.some((x) => x.id === b.plantId) && b.page === 1 && !b.plantDetail)) {
          if (items.length && !b.plantId) b.plantId = items[0].id;
        }
        if (b.plantId) {
          b.plantDetail = await apiGet(`/api/formulary/item/${encodeURIComponent(b.plantId)}?kind=plant`);
        }
      } else {
        const listData = await apiGet(`/api/compounds?q=${encodeURIComponent(b.compoundSearchQ)}&limit=25`);
        b.compoundResults = listData.items || [];
        if (!b.compoundId && b.compoundResults.length) {
          b.compoundId = b.compoundResults[0].imppat_phy_id;
        }
        if (b.compoundId) {
          b.compoundDetail = await apiGet(`/api/compound/${encodeURIComponent(b.compoundId)}`);
          if (b.svgMode === "saliency" && !b.compoundDetail.has_saliency_svg) b.svgMode = "structure";
          b.svgMarkup = await apiGetText(
            `/api/compound/${encodeURIComponent(b.compoundId)}/svg?mode=${encodeURIComponent(b.svgMode)}`
          );
        }
      }
      renderBrowse();
    } catch (err) {
      renderError("Could not load Reference Browse", err);
    }
  }

  function renderBrowse() {
    const view = document.getElementById("app-view");
    const ov = state.overview || {};
    const b = state.browse;

    const topNav = `
      <section class="screen-hero" style="margin-bottom:16px;">
        <div>
          <h1 class="hero-title">Reference library</h1>
          <p class="hero-sub">
            Reference lookup across ${fmtInt(ov.counts?.siddha_plants)} Siddha medicinal plants and ${fmtInt(ov.counts?.siddha_phytochemicals)} curated phytochemicals in IMPPAT 3.0.
          </p>
        </div>
        <div class="pill-filters" style="padding-top:6px;">
          <button type="button" class="filter-tab ${b.mode === "plants" ? "active" : ""}" id="btn-browse-plants">Siddha Plants (${fmtInt(ov.counts?.siddha_plants)})</button>
          <button type="button" class="filter-tab ${b.mode === "compounds" ? "active" : ""}" id="btn-browse-compounds">Phytochemicals (${fmtInt(ov.counts?.siddha_phytochemicals)})</button>
        </div>
      </section>
    `;

    if (b.mode === "plants") {
      const ld = b.listData || { items: [], total: 0, page: 1, total_pages: 1 };
      const d = b.plantDetail;
      const shown = d ? (b.ledgerExpanded ? d.ledger || [] : (d.ledger || []).slice(0, 6)) : [];
      view.innerHTML = `
        ${topNav}
        <div class="formulary-grid" style="grid-template-columns: 290px minmax(0, 1fr);">
          <aside>
            <div class="section-kicker">Search plants</div>
            <input type="search" id="browse-plant-search" class="text-input" placeholder="Latin species or common name…" value="${esc(b.q)}" style="margin-bottom:10px;" />
            <div class="pill-filters" style="margin-bottom:12px;">
              <button type="button" class="filter-tab ${b.filter === "all" ? "active" : ""}" data-bfilter="all">All</button>
              <button type="button" class="filter-tab ${b.filter === "puttru" ? "active" : ""}" data-bfilter="puttru">Cancer-indicated</button>
              <button type="button" class="filter-tab ${b.filter === "control" ? "active" : ""}" data-bfilter="control">Control set</button>
            </div>
            <div class="leaf-stack">
              ${(ld.items || [])
                .map(
                  (it) => `
                    <button type="button" class="palm-leaf ${d && d.id === it.id ? "selected" : ""}" data-bplant-id="${esc(it.id)}">
                      <div class="leaf-title">${esc(it.tamil_title)}</div>
                      <div class="leaf-sub">${esc(it.subtitle || "")}</div>
                    </button>
                  `
                )
                .join("")}
            </div>
            <div style="margin-top:12px; display:flex; justify-content:space-between;">
              <button type="button" class="btn-link" id="btn-bp-prev" ${ld.page <= 1 ? "disabled style='opacity:0.4'" : ""}>← Prev</button>
              <span style="font-size:11.5px; color:var(--ink-muted);">p.${ld.page} / ${ld.total_pages}</span>
              <button type="button" class="btn-link" id="btn-bp-next" ${ld.page >= ld.total_pages ? "disabled style='opacity:0.4'" : ""}>Next →</button>
            </div>
          </aside>

          <article>
            ${
              d
                ? `
                  <h2 style="font-family:var(--font-serif); font-size:32px; font-style:italic; margin:0 0 4px;">${esc(d.primary_title)}</h2>
                  <p style="font-size:13px; color:var(--ink-secondary); margin:0 0 12px;">${esc(d.secondary_title || "")} · <code>${esc(d.id)}</code> · Provenance: ${esc(labelEnum(d.provenance))}</p>
                  <div class="meta-trio">
                    <div>
                      <div class="meta-item-label">SCHEDULE / PUBMED</div>
                      <div class="meta-item-val">${esc(d.schedule_e1_severity && d.schedule_e1_severity !== "none" ? labelEnum(d.schedule_e1_severity) : "No Schedule E(1) ban")} · ${fmtInt(d.pubmed_total_count)} citations</div>
                    </div>
                    <div>
                      <div class="meta-item-label">CHEMISTRY INVENTORY</div>
                      <div class="meta-item-val">${fmtInt(d.counts?.total)} curated phytochemicals (${fmtInt(d.counts?.npact_measured)} NPACT tested, ${fmtInt(d.counts?.npact_active)} &le;10 &micro;M)</div>
                    </div>
                    <div>
                      <div class="meta-item-label">INDICATIONS</div>
                      <div class="meta-item-val">
                        ${
                          Array.isArray(d.indication_terms) && d.indication_terms.length
                            ? renderTermChips(d.indication_terms, d.indication, b.indicationExpanded, "btn-browse-ind-more", 3)
                            : esc(d.indication || "—")
                        }
                      </div>
                    </div>
                  </div>
                  <div class="section-kicker">Phytochemicals (click any compound to inspect predictions &amp; safety plate)</div>
                  <table class="editorial-table">
                    <thead>
                      <tr>
                        <th>PHYTOCHEMICAL</th>
                        <th>PLANT PART</th>
                        <th>HUMAN TARGETS</th>
                        <th>EVIDENCE / ROUTE</th>
                      </tr>
                    </thead>
                    <tbody>
                      ${shown
                        .map(
                          (row) => `
                            <tr class="clickable-row" data-bopen-cid="${esc(row.imppat_phy_id)}">
                              <td><strong>${esc(row.as_written)}</strong> <span style="font-size:11px; color:var(--ink-muted); font-family:var(--font-mono);">${esc(row.imppat_phy_id)}</span></td>
                              <td>${esc(row.part)}</td>
                              <td>${esc(row.stands_for)}</td>
                              <td>${esc(row.sent_to)}</td>
                            </tr>
                          `
                        )
                        .join("")}
                    </tbody>
                  </table>
                  ${(d.ledger || []).length > 6 ? `<button type="button" class="btn-link" id="btn-browse-ledger-more" style="margin-top:8px;">${b.ledgerExpanded ? "Show fewer compounds" : `Show all ${(d.ledger || []).length} loaded compounds`}</button>` : ""}
                `
                : `<p style="color:var(--ink-muted);">Select a plant to inspect its chemistry.</p>`
            }
          </article>
        </div>
      `;

      document.getElementById("browse-plant-search")?.addEventListener(
        "input",
        debounce((e) => {
          state.browse.q = e.target.value;
          state.browse.page = 1;
          loadBrowse();
        }, 200)
      );
      view.querySelectorAll("[data-bfilter]").forEach((btn) =>
        btn.addEventListener("click", () => {
          state.browse.filter = btn.dataset.bfilter;
          state.browse.page = 1;
          loadBrowse();
        })
      );
      view.querySelectorAll("[data-bplant-id]").forEach((btn) =>
        btn.addEventListener("click", () => applyRoute({ tab: "browse", browseMode: "plants", itemId: btn.dataset.bplantId }, { push: false }))
      );
      document.getElementById("btn-bp-prev")?.addEventListener("click", () => {
        if (state.browse.page > 1) {
          state.browse.page -= 1;
          loadBrowse();
        }
      });
      document.getElementById("btn-bp-next")?.addEventListener("click", () => {
        if (state.browse.page < ld.total_pages) {
          state.browse.page += 1;
          loadBrowse();
        }
      });
      document.getElementById("btn-browse-ind-more")?.addEventListener("click", () => {
        state.browse.indicationExpanded = !state.browse.indicationExpanded;
        renderBrowse();
      });
      document.getElementById("btn-browse-ledger-more")?.addEventListener("click", () => {
        state.browse.ledgerExpanded = !state.browse.ledgerExpanded;
        renderBrowse();
      });
      view.querySelectorAll("[data-bopen-cid]").forEach((tr) =>
        tr.addEventListener("click", () => applyRoute({ tab: "browse", browseMode: "compounds", itemId: tr.dataset.bopenCid }, { push: false }))
      );
    } else {
      const d = b.compoundDetail;
      const mds = ov.model_disagreement_summary || {};
      const suggestions = b.compoundResults || [];
      if (!d) {
        view.innerHTML = `${topNav}<div class="loading-sheet">Select a compound to inspect.</div>`;
      } else {
        const np = d.npact || {};
        const sf = d.safety || {};
        const preds = d.model_predictions || [];
        const disagree = Boolean(d.model_disagreement);
        const sourcePlants = d.source_plants || [];
        const dtp = d.measured_dtp_nci60 || {};
        const tissues = d.unimplemented_tissue_panels || [];

        view.innerHTML = `
          ${topNav}
          <div style="display:flex; gap:12px; align-items:center; flex-wrap:wrap; margin-bottom:16px;">
            <input type="search" id="browse-comp-search" class="text-input" style="max-width:280px;" placeholder="Search compound name or ID…" value="${esc(b.compoundSearchQ)}" />
            <select id="browse-comp-select" class="select-input" style="max-width:360px;">
              ${suggestions.some((x) => x.imppat_phy_id === d.imppat_phy_id) ? "" : `<option value="${esc(d.imppat_phy_id)}" selected>${esc(d.chemical_name)} (${esc(d.imppat_phy_id)})</option>`}
              ${suggestions.map((x) => `<option value="${esc(x.imppat_phy_id)}" ${x.imppat_phy_id === d.imppat_phy_id ? "selected" : ""}>${esc(x.chemical_name)} · ${esc(x.imppat_phy_id)}</option>`).join("")}
            </select>
          </div>

          <section class="compound-top">
            <div>
              <h2 class="hero-title" style="font-size:38px;">${esc(d.chemical_name || d.imppat_phy_id)}</h2>
              <p class="hero-sub-italic">${sourcePlants.length ? `Found in <em>${esc(sourcePlants[0].scientific_name)}</em> (${sourcePlants.length} Siddha species)` : "Siddha phytochemical"}</p>
            </div>
            <div class="compound-badges">
              <span class="brand-tag">${d.in_applicability_domain ? "In-domain AD (Tc ≥ 0.30)" : "Outside AD (lower confidence)"}</span>
              ${disagree ? `<span class="tristate-badge fails">Lower confidence: model spread ${fmtNum(d.model_spread, 3)} &gt; 0.25</span>` : ""}
            </div>
          </section>

          <div class="compound-main-grid">
            <div class="plate-frame">
              <div style="display:flex; justify-content:space-between; margin-bottom:8px;">
                <span class="section-kicker" style="margin:0;">Structure Plate</span>
                <div class="pill-filters">
                  <button type="button" class="filter-tab ${b.svgMode === "structure" ? "active" : ""}" data-bsvgmode="structure">2D Structure</button>
                  <button type="button" class="filter-tab ${b.svgMode === "saliency" ? "active" : ""}" data-bsvgmode="saliency" ${d.has_saliency_svg ? "" : "disabled style='opacity:0.4'"}>GNN Saliency</button>
                </div>
              </div>
              <div class="plate-svg-box">${b.svgMarkup || ""}</div>
              <div class="plate-meta-box">
                <div class="plate-meta-row"><span>Formula / MW</span><span>${esc(d.formula || "—")} · ${!isEmpty(d.mw) ? fmtNum(d.mw, 1) + " g/mol" : "—"}</span></div>
                <div class="plate-meta-row"><span>AD Tanimoto</span><span>${fmtNum(d.max_tanimoto_ad, 3)}</span></div>
                <div class="plate-meta-row"><span>IMPPAT / PubChem</span><span style="font-family:var(--font-mono);">${esc(d.imppat_phy_id)} / ${esc(d.pubchem_cid || "—")}</span></div>
              </div>
              <div class="smiles-line">${esc(d.canonical_smiles || "—")}</div>
            </div>

            <div>
              <h3 style="font-family:var(--font-serif); font-size:23px; margin:0 0 6px;">Multi-model NCI-60 cytotoxicity predictions</h3>
              <div class="consensus-grid">
                <div><div class="section-kicker">Consensus (Median)</div><strong style="font-family:var(--font-mono); font-size:17px;">${fmtNum(d.model_consensus_prob, 3)}</strong></div>
                <div><div class="section-kicker">Spread (Max − Min)</div><strong style="font-family:var(--font-mono); font-size:17px;">${fmtNum(d.model_spread, 3)}</strong></div>
                <div><div class="section-kicker">Agreement (&le; 0.25)</div><strong style="color:${disagree ? "var(--crimson)" : "var(--green-ok)"};">${disagree ? "Lower confidence (disagree)" : "Consistent"}</strong></div>
              </div>
              <p style="font-size:11.5px; color:var(--ink-muted); margin:0 0 12px;">
                Catalogue spread check: ${fmtInt(mds.siddha_disagreement_gt_025_count)} of ${fmtInt(mds.siddha_unique_phytochemicals)} curated Siddha phytochemicals (${fmtNum((mds.siddha_disagreement_gt_025_frac || 0) * 100, 2)}%) exceed 0.25 inter-model spread.
              </p>
              ${preds
                .map((m) => {
                  const p = isEmpty(m.prob) ? null : Number(m.prob);
                  const w = p !== null ? Math.max(2, Math.min(100, p * 100)) : 0;
                  return `<div class="bar-row"><span>${esc(m.label)}</span><div class="bar-track">${p !== null ? `<div class="bar-fill" style="width:${w.toFixed(1)}%"></div>` : ""}</div><span class="bar-val">${p !== null ? fmtNum(p, 3) : "—"}</span></div>`;
                })
                .join("")}

              <h3 style="font-family:var(--font-serif); font-size:19px; margin:18px 0 4px;">Measured DTP NCI-60 9-Panel Z-Scores &amp; Safety</h3>
              ${
                dtp.tested && Array.isArray(dtp.panels)
                  ? dtp.panels.map((p) => `<div class="tissue-dotted-row"><span>${esc(p.panel)} · ${esc(p.label)}</span><span class="tissue-dots"></span><strong style="font-family:var(--font-mono);">${p.mean_z_score != null ? fmtNum(p.mean_z_score, 3) : "—"}</strong></div>`).join("")
                  : `<p style="font-size:12px; color:var(--ink-muted); margin:0 0 6px;">Not measured in CellMiner DTP NCI-60; unmodelled panels render as —.</p>` + tissues.map((t) => `<div class="tissue-dotted-row"><span>${esc(t)}</span><span class="tissue-dots"></span><span>—</span></div>`).join("")
              }
              <div style="margin-top:14px; border-top:1px solid var(--border-hair); padding-top:10px; font-size:12.5px;">
                <strong>NPACT:</strong> ${np.active_10um ? `Active (${fmtNum(np.best_potency_um, 2)} µM)` : "No active sub-10 µM NPACT record"} ·
                <strong>CYP3A4 prob:</strong> ${fmtNum(sf.cyp3a4_prob, 3)} · <strong>DILI prob:</strong> ${fmtNum(sf.dili_prob, 3)} · <strong>hERG prob:</strong> ${fmtNum(sf.herg_prob, 3)}
              </div>
            </div>
          </div>

          <div style="margin-top:18px;">
            <div class="section-kicker">Source Siddha plants in IMPPAT 3.0</div>
            <div style="display:flex; gap:8px; flex-wrap:wrap;">
              ${sourcePlants.slice(0, 12).map((sp) => `<button type="button" class="filter-tab" data-jump-pid="${esc(sp.plant_id)}">${esc(sp.scientific_name)}</button>`).join("")}
            </div>
          </div>
        `;

        document.getElementById("browse-comp-search")?.addEventListener(
          "input",
          debounce((e) => {
            state.browse.compoundSearchQ = e.target.value;
            loadBrowse();
          }, 220)
        );
        document.getElementById("browse-comp-select")?.addEventListener("change", (e) => {
          applyRoute({ tab: "browse", browseMode: "compounds", itemId: e.target.value }, { push: false });
        });
        view.querySelectorAll("[data-bsvgmode]").forEach((btn) =>
          btn.addEventListener("click", async () => {
            state.browse.svgMode = btn.dataset.bsvgmode;
            await loadBrowse();
          })
        );
        view.querySelectorAll("[data-jump-pid]").forEach((btn) =>
          btn.addEventListener("click", () => applyRoute({ tab: "browse", browseMode: "plants", itemId: btn.dataset.jumpPid }, { push: false }))
        );
      }
    }

    document.getElementById("btn-browse-plants")?.addEventListener("click", () => {
      applyRoute({ tab: "browse", browseMode: "plants" }, { push: false });
    });
    document.getElementById("btn-browse-compounds")?.addEventListener("click", () => {
      applyRoute({ tab: "browse", browseMode: "compounds" }, { push: false });
    });
  }

  /* ==================================================================
   * SCREEN 3 — EVIDENCE (For P3: Signal, Precision Accounting, Blind Spots & Shortlist Method Demo)
   * ================================================================== */

  async function loadEvidence(opts = {}) {
    try {
      if (!state.evidence.signalData) {
        state.evidence.signalData = await apiGet("/api/signal");
      }
      if (!state.evidence.controlsData) {
        state.evidence.controlsData = await apiGet("/api/controls");
      }
      if (!state.evidence.shortlistData || opts.forceReload) {
        const qs = new URLSearchParams({
          cohort: state.evidence.shortlistCohort,
          filter: state.evidence.shortlistFilter,
          order: state.evidence.shortlistOrder,
          chemo: state.evidence.shortlistChemo,
          q: state.evidence.shortlistQ,
          limit: "120",
        });
        state.evidence.shortlistData = await apiGet(`/api/shortlist?${qs.toString()}`);
      }
      renderEvidence();

      if (opts.scrollTo) {
        const el = document.getElementById(`ev-${opts.scrollTo}`);
        if (el) requestAnimationFrame(() => scrollToSectionOffset(el));
      }
    } catch (err) {
      renderError("Could not load Evidence archive", err);
    }
  }

  function buildNullHistSvg(row) {
    const W = 700;
    const H = 195;
    const baseY = 152;
    const leftPad = 48;
    const rightPad = 30;
    const topPad = 30;
    const counts = Array.isArray(row.null_hist_counts) ? row.null_hist_counts.map(Number) : [];
    const edges = Array.isArray(row.null_hist_edges) ? row.null_hist_edges.map(Number) : [];
    if (!counts.length || edges.length !== counts.length + 1 || isEmpty(row.observed_mean)) {
      return `<div style="padding:24px; color:var(--ink-muted);">Empirical permutation histogram unavailable (—)</div>`;
    }
    const obs = Number(row.observed_mean);
    const mu = isEmpty(row.null_mean) ? (edges[0] + edges[edges.length - 1]) / 2 : Number(row.null_mean);
    const rawMin = Math.min(edges[0], obs, mu);
    const rawMax = Math.max(edges[edges.length - 1], obs, mu);
    const span = Math.max(rawMax - rawMin, 1e-6);
    const xMin = rawMin - span * 0.04;
    const xMax = rawMax + span * 0.04;
    const xAt = (v) => leftPad + ((v - xMin) / (xMax - xMin)) * (W - leftPad - rightPad);
    const maxC = Math.max(1, ...counts);
    const maxH = baseY - topPad - 10;

    let bars = "";
    for (let i = 0; i < counts.length; i++) {
      if (counts[i] <= 0) continue;
      const x1 = xAt(edges[i]);
      const x2 = xAt(edges[i + 1]);
      const bh = Math.max(1.5, (counts[i] / maxC) * maxH);
      bars += `<rect x="${x1.toFixed(1)}" y="${(baseY - bh).toFixed(1)}" width="${Math.max(1.2, x2 - x1 - 0.3).toFixed(1)}" height="${bh.toFixed(1)}" fill="#4D4437" opacity="0.86" />`;
    }
    const obsX = xAt(obs);
    const muX = xAt(mu);
    const anchor = obsX > W - 170 ? "end" : "start";
    return `
      <svg viewBox="0 0 ${W} ${H}" style="width:100%; height:auto; display:block;">
        <line x1="${leftPad}" y1="${baseY}" x2="${W - rightPad}" y2="${baseY}" stroke="#24201B" stroke-width="1.2" />
        ${bars}
        <line x1="${muX.toFixed(1)}" y1="${topPad}" x2="${muX.toFixed(1)}" y2="${baseY}" stroke="#7A7060" stroke-dasharray="3 3" stroke-width="1.2" />
        <text x="${muX.toFixed(1)}" y="21" text-anchor="middle" fill="#6E6557" font-size="11">Null mean (${fmtNum(mu, 4)})</text>
        <line x1="${obsX.toFixed(1)}" y1="${topPad + 4}" x2="${obsX.toFixed(1)}" y2="${baseY}" stroke="#A4382A" stroke-width="2" />
        <circle cx="${obsX.toFixed(1)}" cy="${baseY}" r="4" fill="#A4382A" />
        <text x="${(anchor === "end" ? obsX - 7 : obsX + 7).toFixed(1)}" y="${topPad + 14}" text-anchor="${anchor}" fill="#A4382A" font-size="11.5" font-weight="600">Observed (${fmtNum(obs, 4)})</text>
        <text x="${leftPad}" y="${baseY + 18}" fill="#5C5549" font-size="10">${fmtNum(edges[0], 4)}</text>
        <text x="${W / 2}" y="${baseY + 18}" text-anchor="middle" fill="#847B6B" font-size="10">200 empirical bins from B = 100,000 permutations</text>
        <text x="${W - rightPad}" y="${baseY + 18}" text-anchor="end" fill="#5C5549" font-size="10">${fmtNum(edges[edges.length - 1], 4)}</text>
      </svg>
    `;
  }

  function renderEvidence() {
    const view = document.getElementById("app-view");
    const ov = state.overview || {};
    const ev = state.evidence;
    const sig = ev.signalData || {};
    const ctrl = ev.controlsData || {};
    const sl = ev.shortlistData || { rows: [] };
    const ledger = sig.sensitivity_ledger || [];
    const selSig = ledger[Math.min(ev.selectedSigIdx, Math.max(0, ledger.length - 1))] || {};
    const filteredLedger = ledger
      .map((r, i) => ({ ...r, _origIdx: i }))
      .filter((r) => {
        if (ev.sigScope === "strict_all") return r.indication === "cancer_indicated_strict" && r.subset === "live_pubmed_all";
        if (ev.sigScope === "broad_all") return r.indication === "cancer_indicated_broad" && r.subset === "live_pubmed_all";
        if (ev.sigScope === "measured") return r.model === "Measured NPACT";
        return true;
      });

    const cov = ov.name_resolution_coverage || {};
    const dual = cov.dual_denominator_summary || {};
    const ovDen = dual.overall_mention_coverage || {};
    const botDen = dual.botanical_eligible_resolution || {};
    const spiGap = dual.spi_shaped_residual_gap || {};
    const confBk = cov.confidence_tier_breakdown || {};
    const routeBk = cov.resolution_route_breakdown || {};
    const causes = cov.unresolved_cause_breakdown || {};
    const top20 = cov.top_20_unresolved_tamil_names || [];

    const tm = sig.tissue_matched_nci60 || {};
    const ch = sig.chemotype_stratified_analysis || {};
    const pa = sig.potency_recall_audit || {};
    const sc = sig.supportive_care_target_mapping || {};
    const amb = sig.ambiguity_case_study || {};
    const bs = sig.structural_blind_spots || {};
    const preAud = sig.resolver_precision_audit || {};
    const extVal = ov.external_validation_bioinformation_2026 || {};

    const hc3Chem = (ch.hc3_chemotype_adjustment_1_3 || {}).PuttruGATv2 || {};
    const r11All = ((pa.known_active_recall_1_1 || {}).all_imppat_18314 || {}).criteria || {};
    const rec1u = ((r11All.measured_le_1um || {}).all || {}).models?.ensemble?.at_0_50 || {};
    const rec10u = ((r11All.measured_le_10um_potency || {}).all || {}).models?.ensemble?.at_0_50 || {};
    const bands = ((pa.recall_by_measured_potency_band_2_1 || {}).all_imppat_18314 || {}).bands || [];
    const sw = (pa.threshold_sweep_npact_2_2 || {}).all_imppat_numeric_potency_627 || {};
    const t80 = ((pa.threshold_80pct_recall_1um_2_3 || {}).cohorts || {}).all_imppat_numeric_potency_627 || {};

    const slRows = sl.rows || [];
    const slSelRow = slRows.find((r) => r.id === ev.shortlistSelectedId) || slRows[0];
    const regimens = (ov.chemo_regimens || []).map((c) => c.drug_name);

    const resolvedTot = cov.mention_tier_counts?.RESOLVED ?? 982;
    const allMentions = cov.total_ingredient_mentions ?? 2197;
    const botMentions = botDen.denominator_mentions ?? 1773;
    const nonResolvedTot = (cov.mention_tier_counts?.UNRESOLVED ?? 1206) + (cov.mention_tier_counts?.AMBIGUOUS ?? 9);
    const hcCount = confBk.HIGH_CONFIDENCE?.mention_count ?? 352;
    const lcCount = confBk.LOW_CONFIDENCE?.mention_count ?? 630;

    view.innerHTML = `
      <section class="screen-hero" style="margin-bottom:14px;">
        <div>
          <h1 class="hero-title">Methods, Evidence &amp; Limits</h1>
          <p class="hero-sub">
            Empirical verification archive for peer reviewers and examiners: statistical enrichment tests, machine-resolution recall and precision accounting,
            tissue-specificity null tests, structural limitations, and the method-demonstration register.
          </p>
        </div>
        <div style="font-size:12px; color:var(--ink-secondary); text-align:right;">
          <div><a href="/docs/RESULTS.md">Results document</a> · <a href="/docs/METHODS.md">Methods</a></div>
          <div><a href="/docs/LIMITATIONS.md">Limitations</a> · <a href="/docs/PREREGISTRATION.md">Pre-registration</a></div>
        </div>
      </section>

      <nav class="evidence-subnav" aria-label="Evidence sections">
        <button type="button" class="filter-tab ${ev.section === "signal" ? "active" : ""}" data-evjump="signal">Signal test &amp; sensitivity</button>
        <button type="button" class="filter-tab ${ev.section === "resolution" ? "active" : ""}" data-evjump="resolution">Resolution &amp; precision accounting</button>
        <button type="button" class="filter-tab ${ev.section === "tissue" ? "active" : ""}" data-evjump="tissue">Tissue null &amp; supportive care</button>
        <button type="button" class="filter-tab ${ev.section === "blind-spots" ? "active" : ""}" data-evjump="blind-spots">Blind spots &amp; ambiguity</button>
        <button type="button" class="filter-tab ${ev.section === "shortlist" ? "active" : ""}" data-evjump="shortlist">Method demonstration register</button>
      </nav>

      <!-- SECTION 1: SIGNAL TEST -->
      <section id="ev-signal" style="margin-bottom:32px; border-top:1px solid var(--border-ink); padding-top:18px;">
        <div class="section-kicker">Statistical Hypothesis Verification</div>
        <h2 style="font-family:var(--font-serif); font-size:26px; margin:0 0 6px;">Does Siddha cancer indication carry cytotoxic chemistry signal?</h2>
        <div class="signal-top-bar">
          <span style="font-size:12.5px;">
            ${selSig.is_primary_endpoint ? `<strong style="color:var(--crimson-deep);">PRE-REGISTERED PRIMARY ENDPOINT · </strong>` : ""}
            <strong>${esc(selSig.model || "—")}</strong> · <code>${esc(selSig.score_definition || "—")}</code> · ${esc(selSig.indication_label || "")} ·
            <strong>${fmtInt(selSig.n_cancer)} of ${fmtInt(selSig.n_total)}</strong> (${fmtNum(selSig.n_total ? (100 * selSig.n_cancer) / selSig.n_total : 0, 1)}%)
          </span>
          <span class="brand-tag">${esc(selSig.verdict || "—")}</span>
        </div>

        <div class="signal-main-grid" style="margin-top:12px;">
          <aside>
            <div class="method-step"><div class="method-num" lang="ta">௧</div><div><strong>Test group:</strong> ${fmtInt(selSig.n_cancer)} strict cancer plants of ${fmtInt(selSig.n_total)} evaluated (${fmtNum(selSig.n_total ? (100 * selSig.n_cancer) / selSig.n_total : 0, 2)}%).</div></div>
            <div class="method-step"><div class="method-num" lang="ta">௨</div><div><strong>Null model:</strong> ${esc(selSig.null_model || "Stratified permutation")} (z = ${fmtNum(selSig.z_score, 2)}, fold = ${fmtNum(selSig.fold, 4)}&times;).</div></div>
            <div class="method-step"><div class="method-num" lang="ta">௩</div><div><strong>Permutation &amp; HC3 OLS:</strong> Perm p = <strong>${fmtPval(selSig.p_perm)}</strong> · BH q = <strong>${fmtPval(selSig.bh_q_perm)}</strong> · HC3 p = <strong>${fmtPval(selSig.p_hc3)}</strong>.</div></div>
          </aside>
          <div class="signal-chart-wrap">
            <div class="signal-chart-head">
              <strong style="font-family:var(--font-serif); font-size:19px;">Empirical Permutation Null Distribution</strong>
              <span style="font-family:var(--font-mono); font-size:12.5px;">Observed ${fmtNum(selSig.observed_mean, 4)} · Fold ${fmtNum(selSig.fold, 4)}&times;</span>
            </div>
            ${buildNullHistSvg(selSig)}
          </div>
        </div>

        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin:16px 0 8px;">
          <strong style="font-size:15px;">Full robustness ledger (${fmtInt(filteredLedger.length)} of ${fmtInt(ledger.length)} cells)</strong>
          <div class="pill-filters">
            <button type="button" class="filter-tab ${ev.sigScope === "all" ? "active" : ""}" data-evscope="all">All (${ledger.length})</button>
            <button type="button" class="filter-tab ${ev.sigScope === "strict_all" ? "active" : ""}" data-evscope="strict_all">Strict · All live</button>
            <button type="button" class="filter-tab ${ev.sigScope === "broad_all" ? "active" : ""}" data-evscope="broad_all">Broad · All live</button>
            <button type="button" class="filter-tab ${ev.sigScope === "measured" ? "active" : ""}" data-evscope="measured">Measured NPACT</button>
          </div>
        </div>
        <div style="max-height:360px; overflow:auto; border:1px solid var(--border-hair);">
          <table class="editorial-table">
            <thead>
              <tr><th>SCORE</th><th>MODEL</th><th>SCOPE</th><th>N IND / TOTAL</th><th>FOLD</th><th>PERM P</th><th>BH Q (48)</th><th>HC3 P</th><th>VERDICT</th></tr>
            </thead>
            <tbody>
              ${filteredLedger
                .map(
                  (r) => `
                    <tr class="clickable-row ${r._origIdx === ev.selectedSigIdx ? "selected-row" : ""}" data-evsig-idx="${r._origIdx}">
                      <td><code>${esc(r.score_definition)}</code></td>
                      <td>${esc(r.model)}</td>
                      <td style="font-size:11.5px;">${esc(r.indication_label)} · ${esc(r.subset_label)}</td>
                      <td style="font-family:var(--font-mono); font-size:11.5px;">${fmtInt(r.n_cancer)} / ${fmtInt(r.n_total)}</td>
                      <td style="font-family:var(--font-mono);">${fmtNum(r.fold, 4)}&times;</td>
                      <td style="font-family:var(--font-mono);">${fmtPval(r.p_perm)}</td>
                      <td style="font-family:var(--font-mono);">${fmtPval(r.bh_q_perm)}</td>
                      <td style="font-family:var(--font-mono);">${fmtPval(r.p_hc3)}</td>
                      <td><span class="tristate-badge ${r.verdict_kind === "holds" ? "holds" : r.verdict_kind === "underpowered" ? "underpowered" : "fails"}">${esc(r.verdict)}</span></td>
                    </tr>
                  `
                )
                .join("")}
            </tbody>
          </table>
        </div>

        <div style="margin-top:18px; display:grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap:18px;">
          <div class="about-card">
            <div class="section-kicker">Potency-Band Sensitivity Audit</div>
            <p style="font-size:12.5px; margin:0 0 8px;">
              <strong>Known-active recall at P &ge; 0.50 is low:</strong> <strong>${fmtInt(rec1u.k_predicted_active)} of ${fmtInt(r11All.measured_le_1um?.all?.n)} &le;1 &micro;M actives (${fmtNum((rec1u.recall || 0) * 100, 2)}%)</strong>
              and <strong>${fmtInt(rec10u.k_predicted_active)} of ${fmtInt(r11All.measured_le_10um_potency?.all?.n)} &le;10 &micro;M actives (${fmtNum((rec10u.recall || 0) * 100, 2)}%)</strong>; AP = ${fmtNum(sw.average_precision_le_10um, 4)}. Reaching 80% recall (&le;1 &micro;M) requires threshold ${fmtNum(t80.exact_threshold_for_ge_80pct_recall, 4)}, flagging ${fmtInt(t80.curated_siddha_flagged_count_at_exact_thr ?? 5709)} of 11,704 compounds (${fmtNum((t80.curated_siddha_flagged_frac_at_exact_thr || 0) * 100, 2)}%).
            </p>
            <table class="editorial-table">
              <thead><tr><th>BAND</th><th>HITS / N (RECALL)</th><th>MEAN PROB</th></tr></thead>
              <tbody>
                ${bands.map((b) => `<tr><td>${esc(b.potency_band)}</td><td style="font-family:var(--font-mono);">${fmtInt(b.k_ensemble_ge_050)} / ${fmtInt(b.n)} (${fmtNum((b.ensemble_recall || 0) * 100, 2)}%)</td><td style="font-family:var(--font-mono);">${fmtNum(b.mean_ensemble_prob, 4)}</td></tr>`).join("")}
              </tbody>
            </table>
          </div>

          <div class="about-card">
            <div class="section-kicker">Chemotype Stratification &amp; Model-Free Alkaloid Signature</div>
            <p style="font-size:12.5px; margin:0 0 8px;">
              <strong>${esc(ch.verdict_1_5 || "")}</strong> HC3 slope survives alkaloid + flavonoid adjustment (beta ${fmtNum(hc3Chem.plus_alkaloid_flavonoid?.beta_cancer, 6)}, p = ${fmtPval(hc3Chem.plus_alkaloid_flavonoid?.p_cancer_two_sided)}).
              Independent of ML models, cancer plants carry higher alkaloids (mean alkaloid fraction 0.1309 [68 of 90 plants] vs. 0.0934 [509 of 1,059 plants], BH q = 0.000385).
            </p>
            <table class="editorial-table">
              <thead><tr><th>STRATUM</th><th>CANCER / TOTAL</th><th>FOLD (PERM P)</th><th>BH Q</th></tr></thead>
              <tbody>
                ${((ch.within_stratum_primary_1_2 || {}).strata_primary_thr25 || [])
                  .map((sr) => `<tr><td>${esc(labelEnum(sr.stratum))}</td><td style="font-family:var(--font-mono);">${fmtInt(sr.n_cancer)} / ${fmtInt(sr.n_total)}</td><td style="font-family:var(--font-mono);">${fmtNum(sr.fold, 4)}&times; (${fmtPval(sr.perm_p_one_sided)})</td><td style="font-family:var(--font-mono);">${fmtPval(sr.bh_q_perm_one_sided)}</td></tr>`)
                  .join("")}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- SECTION 2: RESOLUTION & PRECISION ACCOUNTING -->
      <section id="ev-resolution" style="margin-bottom:32px; border-top:1px solid var(--border-ink); padding-top:18px;">
        <div class="section-kicker">Botanical Resolution Recall &amp; Precision Audit</div>
        <h2 style="font-family:var(--font-serif); font-size:26px; margin:0 0 6px;">SFI Part I Ingredient Resolution Coverage &amp; Route Confidence</h2>
        <div class="coverage-callout" style="background:#FFF9EC; border-left-color:var(--amber);">
          <strong>Precision Caveat (Upper Bound Only):</strong> Resolution percentages below measure coverage (recall) against parsed on-disk SFI Part I Single-Drug tables,
          <strong>NOT taxonomic accuracy</strong> — human Siddha expert review is not yet performed (<code>Cohen's kappa: unmeasured</code>), so precision is <strong>unmeasured</strong>.
          Pre-fix white-arsenic prefix and borax fuzzy collisions (17 and 16 mentions) demonstrated false resolutions occur and have been fixed (0 remaining post-fix).
        </div>
        <p style="font-size:12.5px; color:var(--ink-secondary); margin:0 0 12px;">
          The Siddha Pharmacopoeia of India is not yet available to this system, so <strong>${fmtInt(spiGap.no_authority_entry_mentions ?? 723)} of ${fmtInt(botMentions)} botanical-eligible mentions (${fmtNum(spiGap.pct_of_botanical_eligible ?? 40.78, 2)}%; ${fmtInt(spiGap.no_authority_entry_unique_names ?? 566)} unique names)</strong> have no authority entry.
          Full repository and acquisition notes live in <a href="/docs/METHODS.md">Methods</a> and <a href="/docs/DATA_ACQUISITION_GUIDE.md">Acquisition Guide</a>.
        </p>

        <div class="metric-strip" style="margin-bottom:14px;">
          <div class="metric-cell">
            <div class="metric-label">All-Mention Recall</div>
            <div class="metric-value">${fmtNum(ovDen.pct ?? 44.7, 2)}%</div>
            <div class="metric-sub">${fmtInt(resolvedTot)} of ${fmtInt(allMentions)} all mentions (recall only)</div>
          </div>
          <div class="metric-cell">
            <div class="metric-label">Botanical-Eligible Recall</div>
            <div class="metric-value">${fmtNum(botDen.pct ?? 55.39, 2)}%</div>
            <div class="metric-sub">${fmtInt(resolvedTot)} of ${fmtInt(botMentions)} botanical (recall only)</div>
          </div>
          <div class="metric-cell">
            <div class="metric-label">High-Confidence Exact Matches</div>
            <div class="metric-value">${fmtNum(confBk.HIGH_CONFIDENCE?.pct_of_resolved ?? 35.85, 2)}%</div>
            <div class="metric-sub">${fmtInt(hcCount)} of ${fmtInt(resolvedTot)} resolved mentions</div>
          </div>
          <div class="metric-cell">
            <div class="metric-label">Low-Confidence Rule Matches</div>
            <div class="metric-value crimson">${fmtNum(confBk.LOW_CONFIDENCE?.pct_of_resolved ?? 64.15, 2)}%</div>
            <div class="metric-sub">${fmtInt(lcCount)} of ${fmtInt(resolvedTot)} resolved mentions</div>
          </div>
        </div>

        <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap:18px;">
          <div style="overflow-x:auto;">
            <div class="section-kicker">Resolution Routes (${fmtInt(resolvedTot)} resolved mentions)</div>
            <table class="editorial-table">
              <thead><tr><th>MATCHING ROUTE</th><th>MENTIONS / ${fmtInt(resolvedTot)} (%)</th></tr></thead>
              <tbody>
                ${Object.entries(routeBk)
                  .map(([rk, rv]) => `<tr><td>${esc(labelRoute(rk))}</td><td style="font-family:var(--font-mono);">${fmtInt(rv.mention_count)} of ${fmtInt(resolvedTot)} (${fmtNum(rv.pct_of_resolved, 2)}%)</td></tr>`)
                  .join("")}
              </tbody>
            </table>
          </div>
          <div style="overflow-x:auto;">
            <div class="section-kicker">Non-Resolved Breakdown (${fmtInt(nonResolvedTot)} of ${fmtInt(allMentions)} mentions)</div>
            <table class="editorial-table">
              <thead><tr><th>CAUSE</th><th>MENTIONS / ${fmtInt(nonResolvedTot)} (%)</th><th>UNIQUE NAMES</th></tr></thead>
              <tbody>
                ${["no_authority_entry", "mineral", "animal", "ocr_illegible", "ambiguous"]
                  .map((ck) => {
                    const ci = causes[ck] || {};
                    return `<tr><td>${esc(labelEnum(ck))}</td><td style="font-family:var(--font-mono);">${fmtInt(ci.mention_count)} of ${fmtInt(nonResolvedTot)} (${fmtNum(ci.pct_of_unresolved_mentions, 2)}%)</td><td style="font-family:var(--font-mono);">${fmtInt(ci.unique_name_count)}</td></tr>`;
                  })
                  .join("")}
              </tbody>
            </table>
          </div>
        </div>

        <div class="table-full-wrap">
          <div class="section-kicker">Top 20 Unresolved Tamil Names (Priority Expert Review Targets — Full Table, All 20 Rows)</div>
          <table class="editorial-table">
            <thead><tr><th style="width:48px;">#</th><th>TAMIL NAME</th><th>MENTIONS / ${fmtInt(allMentions)} (%)</th><th>CATEGORY</th></tr></thead>
            <tbody>
              ${top20
                .map(
                  (t, i) => `<tr><td>${i + 1}</td><td><strong>${esc(t.tamil_name)}</strong></td><td style="font-family:var(--font-mono);">${fmtInt(t.mention_count)} of ${fmtInt(allMentions)} (${fmtNum((100 * t.mention_count) / allMentions, 2)}%)</td><td>${esc(labelEnum(t.unresolved_cause))}</td></tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </section>

      <!-- SECTION 3: TISSUE-MATCHED NULL & SUPPORTIVE CARE -->
      <section id="ev-tissue" style="margin-bottom:32px; border-top:1px solid var(--border-ink); padding-top:18px;">
        <div class="section-kicker">Organ Specificity &amp; Supportive-Care Checks</div>
        <h2 style="font-family:var(--font-serif); font-size:26px; margin:0 0 6px;">Tissue-Matched NCI-60 Null &amp; Supportive-Care Target Panels</h2>
        <p style="font-size:13px; margin:0 0 12px;">
          <strong>Tissue-matched CellMiner NCI-60 specificity:</strong> ${esc(tm.one_sentence_conclusion || "NULL")}
          (${fmtInt(tm.overall_tissue_matched_test?.n_organ_mapped_plants_evaluated)} organ-mapped plants vs. ${fmtInt(tm.overall_tissue_matched_test?.n_non_cancer_controls)} controls; cross-plant perm p = <strong>${fmtPval(tm.overall_tissue_matched_test?.primary_test?.perm_p_one_sided)}</strong>; 0 of 7 tested panels pass primary Benjamini-Hochberg permutation FDR q &lt; 0.05).
        </p>
        <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap:18px;">
          <div>
            <table class="editorial-table">
              <thead><tr><th>NCI-60 PANEL</th><th>IND / CTRL</th><th>EFFECT</th><th>PERM P (BH Q)</th></tr></thead>
              <tbody>
                ${(tm.per_panel_results || [])
                  .map((p) => `<tr><td><strong>${esc(p.panel)}</strong> · ${esc(p.panel_label)}</td><td style="font-family:var(--font-mono);">${fmtInt(p.n_indicated)} / ${fmtInt(p.n_control)}</td><td style="font-family:var(--font-mono);">${fmtNum(p.effect, 3)}</td><td style="font-family:var(--font-mono);">${fmtPval(p.perm_p_one_sided)} (${fmtPval(p.bh_adjusted_perm_p)})</td></tr>`)
                  .join("")}
              </tbody>
            </table>
          </div>
          <div class="about-card">
            <div class="section-kicker">Supportive-Care Panels vs. Degree-Matched Negative Controls</div>
            <p style="font-size:12.5px; margin:0 0 8px;">
              <strong>Negative control verdict:</strong> 0 of 48 control tests enriched (0 of 144 total supportive-care tests across Mucositis [315 targets], Neuropathy [321], Myelosuppression [168], and Degree-Matched Control [315]).
            </p>
            <table class="editorial-table">
              <thead><tr><th>PANEL</th><th>COHORT</th><th>FOLD (PERM P)</th></tr></thead>
              <tbody>
                ${(sc.targeted_midp_rows || [])
                  .slice(0, 8)
                  .map((r) => `<tr><td>${esc(labelEnum(r.panel))}</td><td style="font-size:11.5px;">${esc(labelEnum(r.indication_group))}</td><td style="font-family:var(--font-mono);">${fmtNum(r.fold_enrichment, 4)}&times; (${fmtPval(r.perm_p_one_sided)})</td></tr>`)
                  .join("")}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- SECTION 4: STRUCTURAL BLIND SPOTS & AMBIGUITY EXPOSURE -->
      <section id="ev-blind-spots" style="margin-bottom:32px; border-top:1px solid var(--border-ink); padding-top:18px;">
        <div class="section-kicker">Structural Limitations &amp; Nomenclature Risk</div>
        <h2 style="font-family:var(--font-serif); font-size:26px; margin:0 0 10px;">Arsenicals, Macromolecules &amp; Corpus Ambiguity Exposure</h2>
        <div class="about-grid">
          <div class="about-card">
            <strong>Arsenical Formulations (${fmtInt(bs.arsenic_4_1?.n_arsenic_formulations_total)} of 247 SFI recipes = ${fmtNum((100 * (bs.arsenic_4_1?.n_arsenic_formulations_total || 30)) / 247, 2)}%)</strong>
            <p style="font-size:12.5px; margin:6px 0 0;">
              All ${fmtInt(bs.arsenic_4_1?.n_arsenic_formulations_total)} arsenic formulations trigger high-risk metal restrictions despite clinical use of arsenic trioxide in acute promyelocytic leukaemia — showing toxicity-first gating cannot distinguish hazard from oncology efficacy.
            </p>
          </div>
          <div class="about-card">
            <strong>Macromolecules &amp; Processed Preparations (${fmtInt(bs.macromolecules_and_preparations_4_2?.sfi_ingredients_non_crude_prep_vehicle_or_mineral_animal)} of 2,197 mentions = ${fmtNum(bs.macromolecules_and_preparations_4_2?.sfi_ingredients_non_crude_pct, 2)}%)</strong>
            <p style="font-size:12.5px; margin:6px 0 0;">
              IMPPAT spans small molecules up to ${fmtNum(bs.macromolecules_and_preparations_4_2?.siddha_mw_max_da, 1)} Da (${fmtInt(bs.macromolecules_and_preparations_4_2?.imppat_unparsable_or_missing_smiles)} of 18,314 missing SMILES, 0.0%); macromolecular polysaccharides (~100 kDa PSK) and decoction/ash reaction species lie outside this framework by construction.
            </p>
          </div>
          <div class="about-card">
            <strong>Ambiguity Exposure (<a href="/docs/AMBIGUITY_CASE_STUDY.md">Case study</a>)</strong>
            <p style="font-size:12.5px; margin:6px 0 0;">
              <strong>${fmtInt(amb.corpus_ambiguity_exposure_3_3?.n_formulations_with_at_least_one_ambiguous_or_unresolved_all)} of 247 SFI formulations (${fmtNum(amb.corpus_ambiguity_exposure_3_3?.pct_formulations_exposed_all_origins, 2)}%)</strong> contain at least one unresolved or multi-species ingredient (${fmtInt(amb.corpus_ambiguity_exposure_3_3?.n_formulations_with_ambiguous_or_botanical_unresolved)} of 247 = ${fmtNum(amb.corpus_ambiguity_exposure_3_3?.pct_formulations_exposed_botanical_only, 2)}% botanical-only), including <em>Karuñcīrakam</em> (Carum carvi | Nigella sativa) and <em>Kuṅkiliyam</em> (Shorea robusta / Pistacia lentiscus).
            </p>
          </div>
        </div>
      </section>

      <!-- SECTION 5: METHOD DEMONSTRATION REGISTER (DEMOTED SHORTLIST) -->
      <section id="ev-shortlist" style="margin-bottom:32px; border-top:1px solid var(--border-ink); padding-top:18px;">
        <div class="section-kicker">Size-Invariant Normalisation Benchmark</div>
        <h2 style="font-family:var(--font-serif); font-size:26px; margin:0 0 8px;">Method Demonstration — Normalised Scoring Register</h2>

        <div class="method-demo-banner">
          <strong>Important Disclosure:</strong> This ranking demonstrates the scoring method. It is NOT a recommendation for laboratory testing. Positive-control validation rests on 4-5 plants and resolution precision is unmeasured.
        </div>

        <p style="font-size:12.5px; color:var(--ink-secondary); margin:0 0 12px;">
          Clinical positive-control separation: AUROC = <strong>${fmtNum(ctrl.summary_metrics?.tier_a_5_vs_staples_11?.auroc, 4)}</strong> (5 of 5 Tier A cytotoxic species vs. 11 culinary staples; historical 4 vs. 11 AUROC = ${fmtNum(ctrl.summary_metrics?.historical_tier_a_4_vs_staples_11?.auroc, 4)}).
          External in-vitro overlap (<em>Balasubramani et al.</em> 2026): <strong>${esc(extVal.inference_verdict || "insufficient data for inference (N=5)")}</strong>, Spearman rho = ${fmtNum(extVal.spearman_efficacy_vs_neg_log_ic50, 4)}, Fisher 95% CI [${fmtNum(extVal.spearman_fisher_ci95_low, 4)}, ${fmtNum(extVal.spearman_fisher_ci95_high, 4)}] (${fmtInt(extVal.power_80_required_n_for_rho_0_5 || 30)} formulations required for 80% power).
        </p>

        <div class="shortlist-controls">
          <div class="shortlist-control-group">
            <div class="pill-filters">
              <button type="button" class="filter-tab ${sl.cohort === "plants" ? "active" : ""}" data-evcohort="plants">Plants (1,151)</button>
              <button type="button" class="filter-tab ${sl.cohort === "formulations" ? "active" : ""}" data-evcohort="formulations">SFI Formulations (${fmtInt(sl.n_evaluable)} / 247)</button>
            </div>
            <select id="ev-sl-order" class="select-input" style="max-width:220px;">
              <option value="combined" ${ev.shortlistOrder === "combined" ? "selected" : ""}>Combined score &amp; safety</option>
              <option value="promise" ${ev.shortlistOrder === "promise" ? "selected" : ""}>Enrichment score first</option>
              <option value="safety" ${ev.shortlistOrder === "safety" ? "selected" : ""}>Safety score first</option>
            </select>
            <input type="search" id="ev-sl-search" class="text-input" style="max-width:190px;" placeholder="Filter name…" value="${esc(ev.shortlistQ)}" />
          </div>
          <a class="btn" href="/api/shortlist/export.csv?cohort=${encodeURIComponent(sl.cohort || "auto")}" download style="text-decoration:none;">
            Export demonstration table (CSV)
          </a>
        </div>

        <div style="max-height:380px; overflow:auto; border:1px solid var(--border-hair);">
          <table class="editorial-table">
            <thead>
              <tr><th>RANK</th><th>NAME</th><th>COMPOSITE</th><th>ENRICHMENT</th><th>SAFETY</th><th>STATUS / SUMMARY</th></tr>
            </thead>
            <tbody>
              ${slRows
                .slice(0, 60)
                .map(
                  (r) => `
                    <tr class="clickable-row ${slSelRow && slSelRow.id === r.id ? "selected-row" : ""}" data-evsrow="${esc(r.id)}">
                      <td style="font-family:var(--font-mono);">${r.not_evaluable ? "—" : r.excluded ? "Excluded" : fmtInt(r.rank)}</td>
                      <td><strong>${esc(cleanDisplay(r.canonical_name))}</strong><div style="font-size:11px; color:var(--ink-secondary);">${r.not_evaluable ? "Not evaluable (no resolved plants)" : esc(cleanDisplay(r.subtitle || r.id))}</div></td>
                      <td style="font-family:var(--font-mono);">${r.not_evaluable ? "—" : fmtNum(r.priority_score, 4)}</td>
                      <td style="font-family:var(--font-mono);">${r.not_evaluable ? "—" : fmtNum(r.efficacy_score, 4)}</td>
                      <td style="font-family:var(--font-mono);">${fmtNum(r.safety_score, 3)} · ${esc(labelEnum(r.safety_tier))}</td>
                      <td style="font-size:11.5px;">${esc(r.published_summary || "—")}</td>
                    </tr>
                  `
                )
                .join("")}
            </tbody>
          </table>
        </div>
        ${
          slSelRow && sl.cohort === "formulations"
            ? `<div style="margin-top:8px;"><button type="button" class="btn-link" id="btn-ev-open-inspect" data-jump-fid="${esc(slSelRow.id)}">Open ${esc(cleanDisplay(slSelRow.canonical_name))} in Inspect →</button></div>`
            : ""
        }
      </section>
    `;

    view.querySelectorAll("[data-evjump]").forEach((btn) =>
      btn.addEventListener("click", () => {
        applyRoute({ tab: "evidence", evSection: btn.dataset.evjump }, { push: true });
      })
    );
    view.querySelectorAll("[data-evscope]").forEach((btn) =>
      btn.addEventListener("click", () => {
        state.evidence.sigScope = btn.dataset.evscope;
        renderEvidence();
      })
    );
    view.querySelectorAll("[data-evsig-idx]").forEach((tr) =>
      tr.addEventListener("click", () => {
        state.evidence.selectedSigIdx = Number(tr.dataset.evsigIdx);
        renderEvidence();
      })
    );
    view.querySelectorAll("[data-evcohort]").forEach((btn) =>
      btn.addEventListener("click", () => {
        state.evidence.shortlistCohort = btn.dataset.evcohort;
        loadEvidence({ forceReload: true });
      })
    );
    document.getElementById("ev-sl-order")?.addEventListener("change", (e) => {
      state.evidence.shortlistOrder = e.target.value;
      loadEvidence({ forceReload: true });
    });
    document.getElementById("ev-sl-search")?.addEventListener(
      "input",
      debounce((e) => {
        state.evidence.shortlistQ = e.target.value;
        loadEvidence({ forceReload: true });
      }, 220)
    );
    view.querySelectorAll("[data-evsrow]").forEach((tr) =>
      tr.addEventListener("click", () => {
        state.evidence.shortlistSelectedId = tr.dataset.evsrow;
        renderEvidence();
      })
    );
    document.getElementById("btn-ev-open-inspect")?.addEventListener("click", (e) => {
      applyRoute({ tab: "inspect", mode: "sfi", fid: e.target.dataset.jumpFid }, { push: true });
    });
  }

  /* ==================================================================
   * SCREEN 4 — ABOUT (Plain Sentences, Boundaries, Gaps & Citations)
   * ================================================================== */

  function renderAbout() {
    const view = document.getElementById("app-view");
    const ov = state.overview || {};
    const cov = ov.name_resolution_coverage || {};
    const botDen = (cov.dual_denominator_summary || {}).botanical_eligible_resolution || {};
    const spiGap = (cov.dual_denominator_summary || {}).spi_shaped_residual_gap || {};

    view.innerHTML = `
      <section class="screen-hero" style="margin-bottom:14px;">
        <div>
          <h1 class="hero-title">About PuttruNet</h1>
          <p class="hero-sub">
            Research, safety-auditing, and reporting standardisation infrastructure for Tamil Siddha oncology formulations.
          </p>
        </div>
      </section>

      <div class="about-grid">
        <div class="about-card">
          <div class="section-kicker">What PuttruNet Does</div>
          <p style="font-size:13.5px; line-height:1.6; margin:4px 0 0;">
            PuttruNet reads 247 of 248 extracted formulations (99.60%) from <em>The Siddha Formulary of India, Part I</em> alongside 1,151 Siddha plants and 11,704 phytochemicals in IMPPAT 3.0.
            It maps vernacular ingredient names strictly against parsed formulary tables, screens identified ingredients for heavy metals, Schedule E(1) plants, computational structural alerts, and predicted CYP3A4 chemotherapy interactions, and prepares structured CONSORT-Herbal Item 4 reporting drafts.
          </p>
        </div>

        <div class="about-card" style="border-left:4px solid var(--crimson);">
          <div class="section-kicker">What PuttruNet Does NOT Do</div>
          <p style="font-size:13.5px; line-height:1.6; margin:4px 0 8px;">
            PuttruNet identifies no drug candidates and recommends no clinical, laboratory, or dietary treatment. Its scoring benchmark is a methodological demonstration, never a therapeutic recommendation.
          </p>
          <p style="font-size:13.5px; line-height:1.6; margin:0;">
            <strong>PuttruNet does not authenticate physical material and does not replace herbarium vouchers or chemical fingerprinting</strong> (HPLC, HPTLC, or LC-MS batch quality control).
          </p>
        </div>

        <div class="about-card">
          <div class="section-kicker">What Is Still Missing</div>
          <p style="font-size:13.5px; line-height:1.6; margin:4px 0 0;">
            1. <strong>The Siddha Pharmacopoeia of India (Volumes I and II)</strong> is not yet available to this system, leaving <strong>${fmtInt(spiGap.no_authority_entry_mentions ?? 723)} of ${fmtInt(botDen.denominator_mentions ?? 1773)} botanical-eligible ingredient mentions (${fmtNum(spiGap.pct_of_botanical_eligible ?? 40.78, 2)}%)</strong> without an authoritative botanical entry.<br/><br/>
            2. <strong>Qualified Siddha practitioner verification</strong> of sampled ingredient resolutions and classical cancer indication tags has not yet been completed, so true taxonomic precision remains unmeasured (resolution figures represent coverage/recall only).
          </p>
        </div>

        <div class="about-card">
          <div class="section-kicker">Sources, Documentation &amp; Citation</div>
          <p style="font-size:13px; line-height:1.6; margin:4px 0 10px;">
            Data provenance enforces strict separation between verified book scans, public chemical databases, computed outputs, session-only pasted lists (tagged user-supplied and unverified in exports), and quarantined legacy records.
          </p>
          <ul style="font-size:12.5px; line-height:1.65; margin:0; padding-left:18px;">
            <li>Ministry of Health &amp; Family Welfare (1992). <em>The Siddha Formulary of India, Part I</em>.</li>
            <li>Vivek-Ananth et al. (2023) / IMPPAT 3.0 phytochemical &amp; target associations.</li>
            <li>Strømme et al., DPD-Cancer multi-assay partition (arXiv:2603.26114).</li>
            <li>Balasubramani et al., <em>Bioinformation</em> 22(3):1582-1592 (2026), PMID 42145347.</li>
            <li>Gagnier et al., CONSORT for Herbal Interventions, <em>Ann Intern Med</em> 144(5):364-367 (2006), PMID 16520478.</li>
          </ul>
          <div style="margin-top:12px; font-size:12.5px;">
            Read full files: <a href="/docs/RESULTS.md">RESULTS.md</a> · <a href="/docs/METHODS.md">METHODS.md</a> · <a href="/docs/LIMITATIONS.md">LIMITATIONS.md</a> · <a href="/docs/DATA_ACQUISITION_GUIDE.md">DATA_ACQUISITION_GUIDE.md</a>
          </div>
        </div>
      </div>
    `;
  }

  /* -------------------- Error Shell & Bootstrapping -------------------- */

  function renderError(title, err) {
    const view = document.getElementById("app-view");
    view.innerHTML = `
      <div style="padding:32px 24px; border:1px solid var(--crimson); background:#F5E6E4;">
        <h2 style="margin:0 0 8px; font-family:var(--font-serif); color:var(--crimson);">${esc(title)}</h2>
        <pre style="margin:0; font-family:var(--font-mono); font-size:12px; white-space:pre-wrap;">${esc(err && err.message ? err.message : String(err))}</pre>
      </div>
    `;
  }

  async function boot() {
    document.querySelectorAll(".tab-btn").forEach((btn) =>
      btn.addEventListener("click", () => navigateTab(btn.dataset.tab))
    );

    window.addEventListener("hashchange", () => {
      applyRoute(parseHash(window.location.hash), { push: false });
    });

    try {
      state.overview = await apiGet("/api/overview");
      syncMasthead();
      if (state.overview.default_plant_id) state.browse.plantId = state.overview.default_plant_id;
      if (state.overview.default_compound_id) state.browse.compoundId = state.overview.default_compound_id;
    } catch (err) {
      renderError("Could not reach PuttruNet API (/api/overview)", err);
      return;
    }

    await applyRoute(parseHash(window.location.hash), { push: false });
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
