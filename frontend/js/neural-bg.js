'use strict';

// ============================================================================
// Swarm Background — murmuration-style flocking with neural links
// Boids form linked clusters, scatter like startled swallows, reform naturally
// ============================================================================

var NeuralBg = (function() {
  var canvas, ctx;
  var W, H;
  var boids = [];
  var mouse = { x: -1000, y: -1000, vx: 0, vy: 0, speed: 0, active: false };
  var raf = null;
  var paused = false;

  var state = { peers: 0, active: 0, health: 1.0 };

  // Whether the animation may run at all — distinct from `paused`, which is the
  // hidden-tab state and resumes by itself.
  var enabled = true;
  var listenersBound = false;

  // Should the swarm animate on this machine, absent an explicit choice?
  //
  // This is a continuous `requestAnimationFrame` loop — ~90 boids with a
  // neighbour search and canvas drawing every frame, for as long as the page is
  // visible — so it is the one thing on this page with an ongoing power cost.
  // CSS animations already honour `prefers-reduced-motion` (style.css), but a
  // canvas loop is invisible to that media query, so somebody who had already
  // asked their device for less motion kept getting all of it.
  //
  // `App.SWARM_ANIM_KEY` is the explicit choice and always wins; with nothing
  // stored, follow the device.
  function shouldAnimate() {
    try {
      var stored = localStorage.getItem(App.SWARM_ANIM_KEY);
      if (stored === '1') return true;
      if (stored === '0') return false;
    } catch (e) { /* private mode — fall through to the device preference */ }
    try {
      return !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    } catch (e) {
      return true;
    }
  }

  // --- Tuning ---
  var BOID_COUNT = 90;
  var MAX_SPEED = 0.7;
  var MAX_FORCE = 0.018;

  // Flocking radii — wider spread than default
  var SEPARATION_DIST = 30;
  var NEIGHBOR_DIST = 120;

  // Link distance — links form/break at this threshold
  var LINK_DIST = 160;
  var LINK_STRONG = 55;
  var LINK_OPACITY = 0.18;

  // Force weights
  var SEPARATION_W = 2.5;     // nodes stay apart
  var ALIGNMENT_W = 0.9;      // clusters move together as a group
  var COHESION_W = 0.3;       // loose cohesion = don't blob up
  var WANDER_W = 0.4;         // gentle drift when calm
  var LINK_PULL_W = 0.08;     // very weak link pull

  // Feelers — long-range probing tendrils
  var FEELER_DIST = 380;      // max reach
  var FEELER_CHANCE = 0.008;  // probability per boid per frame of sending a feeler
  var FEELER_DURATION = 100;  // frames a feeler lives
  var FEELER_OPACITY = 0.12;
  var MAX_FEELERS = 12;       // max simultaneous feelers on screen

  // Mouse
  var MOUSE_ATTRACT_RADIUS = 250;
  var MOUSE_SCATTER_RADIUS = 180;
  var MOUSE_SPEED_THRESH = 6;
  var SCATTER_BURST = 5.0;
  var SCATTER_DECAY = 0.94;

  // Spontaneous startles — cascading wave through the swarm
  var STARTLE_CHANCE = 0.0004;  // ~1 every ~28s
  var STARTLE_RADIUS = 180;     // how far ripple reaches from each startled boid
  var STARTLE_BURST = 1.2;      // initial impulse — gentle swoop
  var STARTLE_CONTAGION = 0.35; // how much energy spreads per wave step
  var STARTLE_WAVE_SPEED = 3;   // frames between each ripple ring expanding
  var STARTLE_RAMP_FRAMES = 12; // frames to ramp up velocity (smooth acceleration)

  // Visual
  var TRAIL_ALPHA = 0.07;
  var PULSE_SPEED = 0.002;
  var DPR = 1;

  // Startle wave queue — [{sourceIdx, frame, ring}]
  var startleWaves = [];

  // Active feelers list
  var feelers = [];

  // Link drawing is batched into this many opacity passes — see "Draw links".
  var LINK_ALPHA_BUCKETS = 8;
  var _linkBuckets = (function() {
    var out = [];
    for (var i = 0; i < LINK_ALPHA_BUCKETS; i++) out.push([]);
    return out;
  })();

  // Spatial grid — see `buildGrid` below for its shape and why.
  var CELL_SIZE = 130;

  function init() {
    canvas = document.getElementById('neural-bg');
    if (!canvas) return;
    ctx = canvas.getContext('2d');
    DPR = Math.min(window.devicePixelRatio || 1, 2);

    resize();
    seed();

    // Bound once. `setEnabled` can be called repeatedly from Settings, and
    // re-running init would stack a second `mousemove` listener each time.
    if (!listenersBound) {
      listenersBound = true;
      window.addEventListener('resize', debounceResize);
      document.addEventListener('mousemove', onMouse);
      document.addEventListener('mouseleave', function() {
        mouse.x = -1000; mouse.y = -1000; mouse.active = false;
        mouse.speed = 0;
      });
      document.addEventListener('visibilitychange', function() {
        if (document.hidden) { paused = true; }
        else { paused = false; if (enabled && !raf) tick(); }
      });
    }

    enabled = shouldAnimate();
    if (enabled) tick();
    else clear();
  }

  // Leave no half-drawn frame behind when the loop stops.
  function clear() {
    if (ctx) ctx.clearRect(0, 0, W, H);
  }

  /// Turn the animation on or off for real — cancelling the frame loop, not
  /// just hiding the canvas. Hiding it would leave the physics and the drawing
  /// running, which is the entire cost being avoided.
  function setEnabled(on) {
    if (!canvas) return;
    enabled = !!on;
    if (enabled) {
      if (!raf && !paused) tick();
    } else {
      if (raf) { cancelAnimationFrame(raf); raf = null; }
      clear();
    }
  }

  var _resizeTimer;
  function debounceResize() {
    clearTimeout(_resizeTimer);
    _resizeTimer = setTimeout(function() {
      resize();
      var area = W * H;
      var target = Math.min(BOID_COUNT, Math.max(30, Math.round(area / 12000)));
      if (Math.abs(boids.length - target) > 10) seed();
    }, 200);
  }

  function resize() {
    W = window.innerWidth;
    H = window.innerHeight;
    canvas.width = W * DPR;
    canvas.height = H * DPR;
    canvas.style.width = W + 'px';
    canvas.style.height = H + 'px';
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  }

  function seed() {
    boids = [];
    // A feeler names two boids by index; re-seeding on a resize can leave
    // fewer, and every frame then read `.scattered` off one that is gone
    // (field report 2026-12-18: twelve page errors on a first load).
    feelers = [];
    var area = W * H;
    var count = Math.min(BOID_COUNT, Math.max(30, Math.round(area / 12000)));

    // Spawn in loose clusters spread wide across the canvas
    var clusterCount = Math.floor(count / 6) + 1;
    var perCluster = Math.ceil(count / clusterCount);

    for (var c = 0; c < clusterCount; c++) {
      var cx = Math.random() * W * 0.9 + W * 0.05;
      var cy = Math.random() * H * 0.9 + H * 0.05;
      var clusterAngle = Math.random() * Math.PI * 2;
      var num = Math.min(perCluster, count - boids.length);

      for (var i = 0; i < num; i++) {
        var a = clusterAngle + (Math.random() - 0.5) * 1.5;
        var spd = 0.3 + Math.random() * 0.6;
        boids.push({
          x: cx + (Math.random() - 0.5) * 150,
          y: cy + (Math.random() - 0.5) * 150,
          vx: Math.cos(a) * spd,
          vy: Math.sin(a) * spd,
          phase: Math.random() * Math.PI * 2,
          wanderAngle: a + (Math.random() - 0.5) * 0.5,
          size: 1.5 + Math.random() * 2,
          energy: 0,
          speedMul: 0.3 + Math.random() * 1.4,
          scattered: 0,
          startleRamp: 0,       // frames remaining for gradual acceleration
          startleAngle: 0,      // direction of startle swoop
          startleStrength: 0    // how hard this boid was startled
        });
      }
    }
  }

  function onMouse(e) {
    var rect = canvas.getBoundingClientRect();
    var nx = e.clientX - rect.left;
    var ny = e.clientY - rect.top;
    if (mouse.active) {
      mouse.vx = nx - mouse.x;
      mouse.vy = ny - mouse.y;
      mouse.speed = Math.sqrt(mouse.vx * mouse.vx + mouse.vy * mouse.vy);
    }
    mouse.x = nx;
    mouse.y = ny;
    mouse.active = true;
    _lastPointerAt = Date.now();
  }

  // The spatial grid is a FLAT array of cells, addressed by integer, and the
  // neighbour walk writes into one scratch array that is reused every boid.
  //
  // It used to be an object keyed by `cx + ',' + cy`, with a fresh result array
  // per boid. That is nine string concatenations and a hash lookup per boid per
  // frame, plus ~90 short-lived arrays — all of it on the main thread, sixty
  // times a second. Removing it is the single biggest win available here and
  // changes nothing on screen: the distance tests below are unchanged, so the
  // same pairs pass them.
  var gridCells = null;
  var GW = 0, GH = 0;
  var _neigh = [];          // scratch, reused
  var _neighCount = 0;
  var _links = [];          // scratch, reused — see "Collect links" in tick()

  // +1 so a boid drifting to -50 still lands in a real cell; clamped so one at
  // W+50 does not run off the end. A clamped boid keeps its true coordinates,
  // and every pair is still distance-checked, so this only widens a candidate
  // set slightly at the edges.
  function cellIndex(x, y) {
    var cx = Math.floor(x / CELL_SIZE) + 1;
    var cy = Math.floor(y / CELL_SIZE) + 1;
    if (cx < 0) cx = 0; else if (cx >= GW) cx = GW - 1;
    if (cy < 0) cy = 0; else if (cy >= GH) cy = GH - 1;
    return cy * GW + cx;
  }

  function buildGrid() {
    var gw = Math.ceil((W + 200) / CELL_SIZE) + 2;
    var gh = Math.ceil((H + 200) / CELL_SIZE) + 2;
    if (!gridCells || gw !== GW || gh !== GH) {
      GW = gw; GH = gh;
      gridCells = new Array(GW * GH);
      for (var c = 0; c < gridCells.length; c++) gridCells[c] = [];
    } else {
      // Truncate rather than reallocate — same cells, no garbage.
      for (var c2 = 0; c2 < gridCells.length; c2++) gridCells[c2].length = 0;
    }
    for (var i = 0; i < boids.length; i++) {
      gridCells[cellIndex(boids[i].x, boids[i].y)].push(i);
    }
  }

  // Fills `_neigh[0.._neighCount)`. Returns nothing: the caller reads the
  // scratch, because handing back a fresh array is the allocation being avoided.
  function collectNeighbors(boid) {
    _neighCount = 0;
    var cx = Math.floor(boid.x / CELL_SIZE) + 1;
    var cy = Math.floor(boid.y / CELL_SIZE) + 1;
    for (var dy = -1; dy <= 1; dy++) {
      var ry = cy + dy;
      if (ry < 0 || ry >= GH) continue;
      var rowBase = ry * GW;
      for (var dx = -1; dx <= 1; dx++) {
        var rx = cx + dx;
        if (rx < 0 || rx >= GW) continue;
        var cell = gridCells[rowBase + rx];
        for (var k = 0; k < cell.length; k++) {
          _neigh[_neighCount++] = cell[k];
        }
      }
    }
  }

  function getColor(alpha) {
    var r, g, b;
    var activity = Math.min(state.active / 5, 1);
    var peerBoost = Math.min(state.peers / 10, 1);
    if (state.health < 0.5) {
      r = 239; g = 68 + Math.round(90 * state.health); b = 68;
    } else if (activity > 0.3) {
      var t = activity;
      r = Math.round(59 * (1 - t) + 34 * t);
      g = Math.round(130 * (1 - t) + 211 * t);
      b = Math.round(246 * (1 - t) + 238 * t);
    } else {
      r = 59; g = 130; b = 246;
    }
    alpha *= (0.4 + 0.6 * peerBoost);
    return 'rgba(' + r + ',' + g + ',' + b + ',' + Math.min(alpha, 1).toFixed(3) + ')';
  }

  function getGlowColor(alpha) {
    if (state.health < 0.5) return 'rgba(239,68,68,' + alpha.toFixed(3) + ')';
    if (state.active > 2) return 'rgba(34,211,238,' + alpha.toFixed(3) + ')';
    return 'rgba(59,130,246,' + alpha.toFixed(3) + ')';
  }

  function limit(vx, vy, max) {
    var mag2 = vx * vx + vy * vy;
    if (mag2 > max * max) {
      var mag = Math.sqrt(mag2);
      return [vx / mag * max, vy / mag * max];
    }
    return [vx, vy];
  }

  var _now = 0;
  var _lastDraw = 0;
  // Last pointer movement, for the calm tier below. Starts at 0 so a page
  // nobody touches is calm from the first frame rather than after a delay.
  var _lastPointerAt = 0;

  // How often the swarm actually advances, as opposed to how often the browser
  // offers us a frame.
  //
  // MEASURED before choosing these (min-of-5 x 600 frames, physics and geometry
  // only, rasterisation on top): one frame costs **1.73 ms at 1280x800**, 1.35
  // at 1920x1080 and 0.50 on a phone — so at the browser's 60 Hz this
  // background alone was **10.4% of a laptop's frame budget**, continuously,
  // for as long as the dashboard was open. It is a slow drift; nobody can tell
  // 30 Hz from 60 Hz on it, and halving the rate halves the cost for no visible
  // change.
  //
  // BUSY is the case that matters most. This page is usually open on the machine
  // running the node, so every millisecond the background takes is one the
  // inference does not get. `state.active` is how many requests this node is
  // working on and the dashboard already pushes it in, so the background can get
  // out of the way while the computer has real work to do.
  //
  // Staying subscribed to `requestAnimationFrame` and skipping the WORK is what
  // makes this cheap, and a `setTimeout` loop would be worse: a backgrounded tab
  // suspends rAF but keeps firing timers, so a timer version would wake a tab
  // that the browser had put to sleep (gotcha, 2026-08-09).
  var FRAME_MS_ACTIVE = 33;   // ~30 Hz — pointer is in play, motion must track it
  var FRAME_MS_CALM = 100;    // ~10 Hz — page open, nobody touching it
  var FRAME_MS_BUSY = 125;    // ~8 Hz  — this node is serving a request
  // How long after the last pointer movement the swarm stays at full rate.
  var CALM_AFTER_MS = 4000;

  // The common case for this page is nobody looking at it: a dashboard left
  // open in a tab that is visible but idle. It does not need 30 Hz to drift,
  // and the pointer is the only thing it reacts to quickly, so full rate is
  // spent only while there IS a pointer to react to. Touching the mouse
  // restores it on the next frame.
  //
  // Slowest applicable rate wins, so a serving node stays slow even if the
  // pointer is moving — the real work outranks the decoration.
  function frameInterval() {
    var ms = FRAME_MS_ACTIVE;
    if (Date.now() - _lastPointerAt > CALM_AFTER_MS) ms = FRAME_MS_CALM;
    if (state.active > 0 && FRAME_MS_BUSY > ms) ms = FRAME_MS_BUSY;
    return ms;
  }

  function tick() {
    if (paused || !enabled) { raf = null; return; }
    raf = requestAnimationFrame(tick);

    var t = Date.now();
    if (t - _lastDraw < frameInterval()) return;
    // Advance the pulse clock by real elapsed time rather than a fixed step, so
    // the motion looks the same at either rate instead of running slow when
    // throttled. Capped so a tab that was asleep does not jump on its first frame.
    _now += Math.min(t - _lastDraw, 200);
    _lastDraw = t;

    ctx.clearRect(0, 0, W, H);

    var n = boids.length;
    buildGrid();

    var mouseDisturbing = mouse.active && mouse.speed > MOUSE_SPEED_THRESH;
    mouse.speed *= 0.85;

    var activityMul = 1.0 + Math.min(state.active, 5) * 0.12;
    var curMaxSpeed = MAX_SPEED * activityMul;
    var curMaxForce = MAX_FORCE * activityMul;

    // --- Collect links for drawing (computed during physics) ---
    // Reused rather than reallocated: this is the last per-frame
    // allocation in the loop, and it grows to a few hundred entries.
    var links = _links;
    links.length = 0;

    // --- Physics ---
    for (var i = 0; i < n; i++) {
      var b = boids[i];
      collectNeighbors(b);
      var calm = Math.max(0, 1 - b.scattered);

      var sepX = 0, sepY = 0, sepCount = 0;
      var aliX = 0, aliY = 0, aliCount = 0;
      var cohX = 0, cohY = 0, cohCount = 0;
      var pullX = 0, pullY = 0, pullCount = 0;

      for (var k = 0; k < _neighCount; k++) {
        var j = _neigh[k];
        if (j === i) continue;
        var other = boids[j];
        var dx = b.x - other.x;
        var dy = b.y - other.y;
        var d2 = dx * dx + dy * dy;

        // Separation — always active
        if (d2 < SEPARATION_DIST * SEPARATION_DIST && d2 > 0) {
          var d = Math.sqrt(d2);
          sepX += dx / d / d;
          sepY += dy / d / d;
          sepCount++;
        }

        // Within neighbor radius — flocking
        if (d2 < NEIGHBOR_DIST * NEIGHBOR_DIST) {
          aliX += other.vx;
          aliY += other.vy;
          aliCount++;
          cohX += other.x;
          cohY += other.y;
          cohCount++;
        }

        // Within link distance — form bond + pull force
        if (d2 < LINK_DIST * LINK_DIST && j > i) {
          var dist = Math.sqrt(d2);
          // Link opacity
          var linkAlpha;
          if (d2 < LINK_STRONG * LINK_STRONG) {
            linkAlpha = LINK_OPACITY;
          } else {
            linkAlpha = LINK_OPACITY * (1 - (dist - LINK_STRONG) / (LINK_DIST - LINK_STRONG));
          }
          // Scattered boids = links fade/break
          linkAlpha *= calm * Math.max(0, 1 - other.scattered);
          // Energy brightens links
          linkAlpha += (b.energy + other.energy) * 0.05;

          if (linkAlpha > 0.005) {
            links.push(i, j, linkAlpha);
          }

          // Linked boids: soft spring — only pull when far, push when too close
          // This lets them orbit and drift within the link rather than clumping
          if (dist > LINK_DIST * 0.6) {
            // Pull gently when drifting apart
            var pullStr = (dist - LINK_DIST * 0.6) / (LINK_DIST * 0.4);
            pullX -= (dx / dist) * pullStr * 0.5;
            pullY -= (dy / dist) * pullStr * 0.5;
            pullCount++;
          }
        }
      }

      var fx = 0, fy = 0;

      // Separation
      if (sepCount > 0) {
        var sv = limit(sepX, sepY, curMaxForce);
        fx += sv[0] * SEPARATION_W;
        fy += sv[1] * SEPARATION_W;
      }

      // Alignment — weakened during scatter
      if (aliCount > 0) {
        aliX /= aliCount; aliY /= aliCount;
        var desired = limit(aliX, aliY, curMaxSpeed);
        var av = limit(desired[0] - b.vx, desired[1] - b.vy, curMaxForce);
        fx += av[0] * ALIGNMENT_W * calm;
        fy += av[1] * ALIGNMENT_W * calm;
      }

      // Cohesion — the main swarming force, weakened during scatter
      if (cohCount > 0) {
        var tcx = cohX / cohCount - b.x;
        var tcy = cohY / cohCount - b.y;
        var cv = limit(tcx, tcy, curMaxForce);
        fx += cv[0] * COHESION_W * calm;
        fy += cv[1] * COHESION_W * calm;
      }

      // Link pull — bonded boids spring together
      if (pullCount > 0) {
        var pv = limit(pullX / pullCount, pullY / pullCount, curMaxForce);
        fx += pv[0] * LINK_PULL_W * calm;
        fy += pv[1] * LINK_PULL_W * calm;
      }

      // Wander — slow lazy drift when calm, erratic when startled
      var wanderMul = 1 + b.scattered * 4;
      b.wanderAngle += (Math.random() - 0.5) * (0.25 + b.scattered * 3.0);
      if (Math.random() < 0.003 + b.scattered * 0.08) {
        b.wanderAngle += (Math.random() - 0.5) * Math.PI * 0.5;
      }
      fx += Math.cos(b.wanderAngle) * curMaxForce * WANDER_W * wanderMul;
      fy += Math.sin(b.wanderAngle) * curMaxForce * WANDER_W * wanderMul;

      // --- Mouse ---
      if (mouse.active) {
        var mx = b.x - mouse.x;
        var my = b.y - mouse.y;
        var md2 = mx * mx + my * my;
        var md = Math.sqrt(md2 + 1);

        if (mouseDisturbing && md < MOUSE_SCATTER_RADIUS) {
          // Startled scatter — burst away with random spray
          var intensity = (1 - md / MOUSE_SCATTER_RADIUS);
          var burst = intensity * SCATTER_BURST;
          var fleeAngle = Math.atan2(my, mx) + (Math.random() - 0.5) * 1.5;
          b.vx += Math.cos(fleeAngle) * burst;
          b.vy += Math.sin(fleeAngle) * burst;
          b.scattered = Math.min(1, b.scattered + intensity * 0.7);
          b.energy = Math.min(1, b.energy + intensity * 0.4);
        } else if (!mouseDisturbing && md < MOUSE_ATTRACT_RADIUS && md > 25) {
          // Gentle attraction to calm cursor
          var attract = (1 - md / MOUSE_ATTRACT_RADIUS) * curMaxForce * 0.4 * calm;
          fx -= (mx / md) * attract;
          fy -= (my / md) * attract;
        }
      }

      // Scatter decay — gradually calm down and reform
      b.scattered *= SCATTER_DECAY;

      // Spontaneous startle — initiates a wave, not an instant burst
      if (b.scattered < 0.1 && Math.random() < STARTLE_CHANCE) {
        var burstAngle = Math.random() * Math.PI * 2;
        b.startleRamp = STARTLE_RAMP_FRAMES;
        b.startleAngle = burstAngle;
        b.startleStrength = STARTLE_BURST;
        b.scattered = 0.7;
        b.energy = 0.5;
        // Queue the wave — it will spread outward over multiple frames
        startleWaves.push({ originX: b.x, originY: b.y, frame: 0, ring: 0 });
      }

      // Startle ramp-up — smooth acceleration over several frames instead of instant pop
      if (b.startleRamp > 0) {
        var rampFraction = 1 - (b.startleRamp / STARTLE_RAMP_FRAMES); // 0→1
        // Ease-in curve: slow start, accelerate
        var ease = rampFraction * rampFraction;
        var impulse = b.startleStrength * ease / STARTLE_RAMP_FRAMES * 2.5;
        b.vx += Math.cos(b.startleAngle) * impulse;
        b.vy += Math.sin(b.startleAngle) * impulse;
        b.startleRamp--;
      }

      // Soft boundaries
      var margin = 50;
      if (b.x < margin) fx += curMaxForce * (margin - b.x) / margin;
      if (b.x > W - margin) fx -= curMaxForce * (b.x - (W - margin)) / margin;
      if (b.y < margin) fy += curMaxForce * (margin - b.y) / margin;
      if (b.y > H - margin) fy -= curMaxForce * (b.y - (H - margin)) / margin;

      // Apply
      b.vx += fx;
      b.vy += fy;

      // Speed limit — burst higher when scattered
      var boidMax = curMaxSpeed * b.speedMul * (1 + b.scattered * 2);
      var lim = limit(b.vx, b.vy, boidMax);
      b.vx = lim[0];
      b.vy = lim[1];

      // Damping — smooth glide
      b.vx *= 0.99;
      b.vy *= 0.99;

      // Minimum drift
      var spd2 = b.vx * b.vx + b.vy * b.vy;
      if (spd2 < 0.03) {
        b.vx += (Math.random() - 0.5) * 0.12;
        b.vy += (Math.random() - 0.5) * 0.12;
      }

      b.x += b.vx;
      b.y += b.vy;

      if (b.x < -50) b.x = W + 50;
      if (b.x > W + 50) b.x = -50;
      if (b.y < -50) b.y = H + 50;
      if (b.y > H + 50) b.y = -50;

      if (state.active > 0 && Math.random() < 0.02 * state.active) b.energy = 1.0;
      b.energy *= 0.95;

      // --- Spawn feelers ---
      // Random chance: a boid reaches out toward a distant boid
      if (feelers.length < MAX_FEELERS && b.scattered < 0.3 && Math.random() < FEELER_CHANCE) {
        // Find a distant boid (outside link range, within feeler range)
        var candidates = [];
        for (var fi = 0; fi < n; fi++) {
          if (fi === i) continue;
          var fdx = b.x - boids[fi].x;
          var fdy = b.y - boids[fi].y;
          var fd2 = fdx * fdx + fdy * fdy;
          if (fd2 > LINK_DIST * LINK_DIST && fd2 < FEELER_DIST * FEELER_DIST) {
            candidates.push(fi);
          }
        }
        if (candidates.length > 0) {
          var target = candidates[Math.floor(Math.random() * candidates.length)];
          feelers.push({
            from: i,
            to: target,
            age: 0,
            life: FEELER_DURATION + Math.floor(Math.random() * 40),
            progress: 0  // 0→1 how far the tendril has reached
          });
        }
      }
    }

    // --- Propagate startle waves ---
    for (var wi = startleWaves.length - 1; wi >= 0; wi--) {
      var wave = startleWaves[wi];
      wave.frame++;
      // Every WAVE_SPEED frames, expand the ring
      if (wave.frame % STARTLE_WAVE_SPEED === 0) {
        wave.ring++;
        var innerR = (wave.ring - 1) * 60;  // previous ring edge
        var outerR = wave.ring * 60;         // current ring edge
        // Infect boids within this ring
        for (var bi = 0; bi < n; bi++) {
          var wb = boids[bi];
          if (wb.startleRamp > 0) continue;  // already startling
          if (wb.scattered > 0.4) continue;  // already panicked
          var wdx = wb.x - wave.originX;
          var wdy = wb.y - wave.originY;
          var wd = Math.sqrt(wdx * wdx + wdy * wdy);
          if (wd >= innerR && wd < outerR) {
            var falloff = 1 - (wd / (outerR + 60));  // weaker at edges
            if (falloff < 0.1) continue;
            var fleeAngle = Math.atan2(wdy, wdx) + (Math.random() - 0.5) * 0.8;
            wb.startleRamp = STARTLE_RAMP_FRAMES;
            wb.startleAngle = fleeAngle;
            wb.startleStrength = STARTLE_BURST * falloff * STARTLE_CONTAGION;
            wb.scattered = Math.min(1, wb.scattered + falloff * STARTLE_CONTAGION);
            wb.energy = Math.min(1, wb.energy + falloff * 0.25);
          }
        }
      }
      // Wave dies after reaching max radius
      if (wave.ring * 60 > STARTLE_RADIUS * 2.5) {
        startleWaves.splice(wi, 1);
      }
    }

    // --- Update feelers ---
    for (var fi = feelers.length - 1; fi >= 0; fi--) {
      var f = feelers[fi];
      f.age++;
      // Progress: grows out then holds then fades
      if (f.age < f.life * 0.3) {
        f.progress = f.age / (f.life * 0.3); // extend
      } else {
        f.progress = 1; // fully extended, then fading
      }
      // Remove expired or if source/target scattered
      if (f.age >= f.life || boids[f.from].scattered > 0.5 || boids[f.to].scattered > 0.5) {
        feelers.splice(fi, 1);
      }
    }

    // --- Draw links ---
    //
    // Batched by opacity into LINK_ALPHA_BUCKETS passes, rather than one
    // `beginPath`/`strokeStyle`/`stroke` per link. On a 1280x800 window there
    // are roughly six hundred links a frame, so the old form was ~2400 canvas
    // calls and ~600 style changes every frame; a style change is the expensive
    // one, because it makes the rasteriser reconsider its state.
    //
    // Quantising alpha is invisible here: `LINK_OPACITY` is 0.18, so eight
    // buckets are 0.0225 apart at the very top of the range and closer below it.
    ctx.lineWidth = 0.8;
    for (var bkt = 0; bkt < LINK_ALPHA_BUCKETS; bkt++) {
      _linkBuckets[bkt].length = 0;
    }
    var maxAlpha = LINK_OPACITY + 0.1;   // links can exceed LINK_OPACITY via energy
    for (var l = 0; l < links.length; l += 3) {
      var la = links[l + 2];
      var bi = Math.floor((la / maxAlpha) * LINK_ALPHA_BUCKETS);
      if (bi < 0) bi = 0; else if (bi >= LINK_ALPHA_BUCKETS) bi = LINK_ALPHA_BUCKETS - 1;
      var bucket = _linkBuckets[bi];
      bucket[bucket.length] = links[l];
      bucket[bucket.length] = links[l + 1];
    }
    for (var bkt2 = 0; bkt2 < LINK_ALPHA_BUCKETS; bkt2++) {
      var pairs = _linkBuckets[bkt2];
      if (!pairs.length) continue;
      // Centre of the bucket, so quantising does not systematically darken.
      ctx.strokeStyle = getColor((bkt2 + 0.5) / LINK_ALPHA_BUCKETS * maxAlpha);
      ctx.beginPath();
      for (var pi = 0; pi < pairs.length; pi += 2) {
        var a = boids[pairs[pi]];
        var ob = boids[pairs[pi + 1]];
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(ob.x, ob.y);
      }
      ctx.stroke();
    }

    // --- Draw feelers ---
    // Animated tendrils reaching from one boid toward a distant one
    for (var fi = 0; fi < feelers.length; fi++) {
      var f = feelers[fi];
      var fa = boids[f.from];
      var fb = boids[f.to];
      var fdx = fb.x - fa.x;
      var fdy = fb.y - fa.y;

      // Fade: ramp up, hold, ramp down
      var fadeIn = Math.min(f.age / (f.life * 0.15), 1);
      var fadeOut = Math.max(0, 1 - (f.age - f.life * 0.7) / (f.life * 0.3));
      var alpha = FEELER_OPACITY * fadeIn * fadeOut;
      if (alpha < 0.003) continue;

      // Draw as a dashed/dotted tendril extending from source toward target
      var endX = fa.x + fdx * f.progress;
      var endY = fa.y + fdy * f.progress;
      var dist = Math.sqrt(fdx * fdx + fdy * fdy);

      // Main tendril line
      ctx.strokeStyle = getColor(alpha);
      ctx.lineWidth = 0.6;
      ctx.setLineDash([4, 6]);
      ctx.beginPath();
      ctx.moveTo(fa.x, fa.y);
      ctx.lineTo(endX, endY);
      ctx.stroke();
      ctx.setLineDash([]);

      // Small dot at the tip of the feeler
      if (f.progress > 0.1) {
        ctx.fillStyle = getColor(alpha * 1.5);
        ctx.beginPath();
        ctx.arc(endX, endY, 1.5, 0, Math.PI * 2);
        ctx.fill();
      }

      // If feeler reaches target (progress ~1 and boids close enough), flash the endpoint
      if (f.progress > 0.95) {
        var reachDx = endX - fb.x;
        var reachDy = endY - fb.y;
        var reachD = Math.sqrt(reachDx * reachDx + reachDy * reachDy);
        if (reachD < 15) {
          ctx.fillStyle = getGlowColor(alpha * 2);
          ctx.beginPath();
          ctx.arc(fb.x, fb.y, 3, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // --- Draw boids ---
    for (var i = 0; i < n; i++) {
      var b = boids[i];
      var angle = Math.atan2(b.vy, b.vx);
      var nodePulse = Math.sin(_now * PULSE_SPEED + b.phase) * 0.2 + 0.8;
      var size = b.size * nodePulse;

      var energyGlow = b.energy * 0.5;
      var scatterGlow = b.scattered * 0.3;

      var mouseGlow = 0;
      if (mouse.active) {
        var mdx = b.x - mouse.x;
        var mdy = b.y - mouse.y;
        var md2 = mdx * mdx + mdy * mdy;
        if (md2 < MOUSE_ATTRACT_RADIUS * MOUSE_ATTRACT_RADIUS) {
          mouseGlow = (1 - md2 / (MOUSE_ATTRACT_RADIUS * MOUSE_ATTRACT_RADIUS)) * 0.4;
        }
      }

      var alpha = 0.55 + mouseGlow + energyGlow + scatterGlow;
      var s = size + mouseGlow * 2.5 + energyGlow * 2 + scatterGlow * 1.5;
      var headLen = s * 2;
      var tailWidth = s * 1.1;

      ctx.fillStyle = getColor(Math.min(alpha, 1));
      ctx.beginPath();
      ctx.moveTo(b.x + Math.cos(angle) * headLen, b.y + Math.sin(angle) * headLen);
      ctx.lineTo(b.x + Math.cos(angle + 2.5) * tailWidth, b.y + Math.sin(angle + 2.5) * tailWidth);
      ctx.lineTo(b.x + Math.cos(angle - 2.5) * tailWidth, b.y + Math.sin(angle - 2.5) * tailWidth);
      ctx.closePath();
      ctx.fill();

      if (mouseGlow > 0.15 || energyGlow > 0.25 || scatterGlow > 0.15) {
        var haloAlpha = Math.max(mouseGlow, energyGlow, scatterGlow) * 0.12;
        ctx.fillStyle = getGlowColor(haloAlpha);
        ctx.beginPath();
        ctx.arc(b.x, b.y, s * 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  function updateState(data) {
    if (data.peers !== undefined) state.peers = data.peers;
    if (data.active_requests !== undefined) state.active = data.active_requests;
    if (data.peers !== undefined) {
      state.health = data.peers > 0 ? 1.0 : 0.7;
    }
  }

  function setHealth(h) {
    state.health = Math.max(0, Math.min(1, h));
  }

  return {
    init: init,
    updateState: updateState,
    setHealth: setHealth,
    setEnabled: setEnabled,
    shouldAnimate: shouldAnimate
  };
})();
