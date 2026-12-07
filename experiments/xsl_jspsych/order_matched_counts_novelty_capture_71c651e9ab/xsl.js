/*
 * Cross-situational word learning runtime for jsPsych 7.
 *
 * Runs one frozen design from the Phase 3 queue (window.XSL_DESIGN, written by
 * scripts/xsl/export_jspsych.py). The training sequence is the frozen one, in
 * its frozen order: the theories' predictions were computed on exactly this
 * sequence. Per participant, only presentation details are randomised: which
 * pseudoword and which picture stand for each design label, the order words
 * are spoken within a trial, the objects' screen positions, and the test order.
 * None of these change any theory's prediction.
 *
 * Stimuli: by default words are spoken with the browser's speech synthesis and
 * objects are generated coloured shapes, so the experiment runs with no files
 * (piloting only: the shapes are nameable, unlike the novel objects used in the
 * corpus experiments). For a real run set XSL_CONFIG.imageFiles and
 * XSL_CONFIG.audioFiles (see README.md).
 */

/* global initJsPsych, jsPsychHtmlKeyboardResponse, jsPsychHtmlButtonResponse,
   jsPsychInstructions, jsPsychPreload */

const XSL_DEFAULTS = {
  objectOnsetMs: 1000,   // objects shown alone before the first word
  wordMs: 1000,          // one word slot (speech starts at its onset)
  postWordsMs: 500,      // objects stay up after the last word
  itiMs: 500,            // blank between training trials
  testWordDelayMs: 300,  // delay before the probe word is spoken at test
  showWordText: false,   // also print the words (e.g. for a text-only pilot)
  speechRate: 0.8,
  // 40 two-syllable pseudowords (CVCV / CVCCV), none an English word
  pseudowords: [
    "bosa", "gasser", "manu", "colat", "kaki", "regli", "pafe", "tozo", "wug", "dax",
    "blicket", "fepo", "lirdo", "nalt", "zorch", "veeba", "plome", "tursy", "glaff", "mipen",
    "sarno", "kepo", "dulpa", "hinto", "worbel", "jessa", "ralop", "toma", "fiffin", "zaba",
    "pilk", "nunce", "gorpa", "sibu", "lemka", "vorn", "chinko", "deffa", "moob", "yaffle",
  ],
  imageFiles: null,      // array of image URLs, one per object needed (at least n_objects)
  audioFiles: null,      // {pseudoword: url}; when set, these play instead of speech synthesis
  completionUrl: null,   // e.g. a Prolific completion link; the participant is sent there at the end
  saveLocalCsv: true,    // download the data as CSV at the end (useful for piloting)
  onFinish: null,        // function(jsPsych) to send data to a server (e.g. JATOS, Pavlovia)
};

const XSL = (() => {
  const SHAPES = ["circle", "square", "triangle", "diamond", "hexagon", "star"];
  const COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"];

  function shapeName(i) {
    return `${SHAPES[i % SHAPES.length]}-${COLOURS[Math.floor(i / SHAPES.length) % COLOURS.length]}`;
  }

  function shapeSvg(i) {
    const shape = SHAPES[i % SHAPES.length];
    const fill = COLOURS[Math.floor(i / SHAPES.length) % COLOURS.length];
    const body = {
      circle: '<circle cx="50" cy="50" r="38"/>',
      square: '<rect x="14" y="14" width="72" height="72" rx="6"/>',
      triangle: '<polygon points="50,10 90,86 10,86"/>',
      diamond: '<polygon points="50,8 92,50 50,92 8,50"/>',
      hexagon: '<polygon points="28,12 72,12 94,50 72,88 28,88 6,50"/>',
      star: '<polygon points="50,6 61,38 95,38 67,58 78,92 50,71 22,92 33,58 5,38 39,38"/>',
    }[shape];
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><g fill="${fill}">${body}</g></svg>`;
    return "data:image/svg+xml;utf8," + encodeURIComponent(svg);
  }

  function shuffle(xs) {
    const a = xs.slice();
    for (let i = a.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [a[i], a[j]] = [a[j], a[i]];
    }
    return a;
  }

  function uniqueLabels(arm) {
    const words = new Set();
    const objects = new Set();
    arm.trials.forEach(([ws, os]) => { ws.forEach((w) => words.add(w)); os.forEach((o) => objects.add(o)); });
    arm.test.forEach((t) => { words.add(t.word); t.candidates.forEach((o) => objects.add(o)); });
    return { words: [...words], objects: [...objects] };
  }

  function speaker(cfg) {
    const players = {};
    return function speak(word) {
      if (cfg.audioFiles && cfg.audioFiles[word]) {
        const a = players[word] || (players[word] = new Audio(cfg.audioFiles[word]));
        a.currentTime = 0;
        a.play();
        return;
      }
      if (window.speechSynthesis) {
        const u = new SpeechSynthesisUtterance(word);
        u.rate = cfg.speechRate;
        window.speechSynthesis.cancel();
        window.speechSynthesis.speak(u);
      }
    };
  }

  function img(src, label, size) {
    return `<img class="xsl-obj" src="${src}" data-label="${label}" style="width:${size}px;height:${size}px">`;
  }

  function run(design, userConfig) {
    const cfg = Object.assign({}, XSL_DEFAULTS, userConfig || {});
    // ?debug=1: 20x faster training, words printed, no CSV download (for checking a build)
    if (new URLSearchParams(window.location.search).get("debug")) {
      Object.assign(cfg, { objectOnsetMs: 50, wordMs: 50, postWordsMs: 25, itiMs: 25, showWordText: true,
                           saveLocalCsv: false, completionUrl: null });
    }
    const arm = design.arms[0];
    const { words, objects } = uniqueLabels(arm);
    if (cfg.pseudowords.length < words.length) throw new Error("not enough pseudowords");

    const pseudo = {};
    shuffle(cfg.pseudowords).slice(0, words.length).forEach((p, i) => { pseudo[words[i]] = p; });
    const order = shuffle([...Array(cfg.imageFiles ? cfg.imageFiles.length : 36).keys()]);
    const pool = order.map((i) => (cfg.imageFiles ? cfg.imageFiles[i] : shapeSvg(i)));
    if (pool.length < objects.length) throw new Error(`need ${objects.length} images, have ${pool.length}`);
    const picture = {};
    const pictureName = {};
    objects.forEach((o, i) => {
      picture[o] = pool[i];
      pictureName[o] = cfg.imageFiles ? cfg.imageFiles[order[i]] : shapeName(order[i]);
    });

    const params = new URLSearchParams(window.location.search);
    const speak = speaker(cfg);
    const timers = [];
    const clearTimers = () => { while (timers.length) clearTimeout(timers.pop()); };

    const jsPsych = initJsPsych({
      on_finish: () => {
        if (cfg.onFinish) cfg.onFinish(jsPsych);
        if (cfg.saveLocalCsv) jsPsych.data.get().localSave("csv", `${design.id}_${Date.now()}.csv`);
        if (cfg.completionUrl) window.location.href = cfg.completionUrl;
      },
    });
    window.XSL_JSPSYCH = jsPsych;  // for onFinish hooks and checking data in the console
    jsPsych.data.addProperties({
      design_id: design.id,
      design_sha256: design.sha256,
      arm: arm.name,
      prolific_pid: params.get("PROLIFIC_PID"),
      study_id: params.get("STUDY_ID"),
      session_id: params.get("SESSION_ID"),
    });

    const timeline = [];
    if (cfg.imageFiles) timeline.push({ type: jsPsychPreload, images: pool.slice(0, objects.length) });
    timeline.push({
      type: jsPsychInstructions,
      pages: [
        "<p>In this study you will see some new objects and hear some new words.</p>" +
        "<p>On each screen you will see one or more objects and hear one or more words.<br>" +
        "Each word belongs to one object, but you will not be told which one.</p>" +
        "<p>Try to work out which word goes with which object.<br>At the end we will test you.</p>",
        "<p>Please turn your sound on and use headphones if you can.</p>" +
        "<p>The words are spoken; there is nothing to click during the learning part.</p>",
      ],
      show_clickable_nav: true,
      button_label_next: "Continue",
      data: { phase: "instructions" },
      on_finish: () => speak(""),  // unlocks audio / speech after a user gesture
    });

    arm.trials.forEach(([ws, os], t) => {
      const spoken = shuffle(ws);
      const shown = shuffle(os);
      const size = shown.length > 4 ? 120 : 160;
      const duration = cfg.objectOnsetMs + spoken.length * cfg.wordMs + cfg.postWordsMs;
      timeline.push({
        type: jsPsychHtmlKeyboardResponse,
        stimulus: `<div class="xsl-row">${shown.map((o) => img(picture[o], o, size)).join("")}</div>` +
          `<p class="xsl-word" id="xsl-word">&nbsp;</p>`,
        choices: "NO_KEYS",
        trial_duration: duration,
        post_trial_gap: cfg.itiMs,
        data: { phase: "train", train_index: t, words: ws, objects: os, spoken: spoken.map((w) => pseudo[w]),
                shown_order: shown },
        on_load: () => {
          spoken.forEach((w, k) => {
            timers.push(setTimeout(() => {
              speak(pseudo[w]);
              if (cfg.showWordText) document.getElementById("xsl-word").textContent = pseudo[w];
            }, cfg.objectOnsetMs + k * cfg.wordMs));
          });
        },
        on_finish: clearTimers,
      });
    });

    timeline.push({
      type: jsPsychInstructions,
      pages: ["<p>That is the end of the learning part.</p>" +
              "<p>Now you will hear each word again. Click the object you think it belongs to.<br>" +
              "If you are not sure, take your best guess.</p>"],
      show_clickable_nav: true,
      button_label_next: "Start the test",
      data: { phase: "instructions" },
    });

    shuffle(arm.test).forEach((item) => {
      const cands = shuffle(item.candidates);
      const size = cands.length > 12 ? 90 : cands.length > 6 ? 110 : 140;
      timeline.push({
        type: jsPsychHtmlButtonResponse,
        stimulus: `<p class="xsl-prompt">Which object goes with this word?</p>` +
          `<p class="xsl-word">${cfg.showWordText ? pseudo[item.word] : "&nbsp;"}</p>` +
          `<button type="button" class="jspsych-btn xsl-replay" id="xsl-replay">Hear it again</button>`,
        choices: cands.map((o) => img(picture[o], o, size)),
        button_html: '<button class="jspsych-btn xsl-choice">%choice%</button>',
        data: { phase: "test", word: item.word, pseudoword: pseudo[item.word], correct_object: item.correct,
                group: item.group, candidates: cands },
        on_load: () => {
          timers.push(setTimeout(() => speak(pseudo[item.word]), cfg.testWordDelayMs));
          document.getElementById("xsl-replay").addEventListener("click", () => speak(pseudo[item.word]));
        },
        on_finish: (data) => {
          clearTimers();
          data.chosen_object = cands[data.response];
          data.correct = data.chosen_object === item.correct ? 1 : 0;
        },
      });
    });

    timeline.push({
      type: jsPsychHtmlButtonResponse,
      stimulus: "<p>Thank you, you have finished.</p>",
      choices: ["Finish"],
      data: { phase: "end", word_map: JSON.stringify(pseudo), object_map: JSON.stringify(pictureName) },
    });

    jsPsych.run(timeline);
    return jsPsych;
  }

  return { run };
})();
