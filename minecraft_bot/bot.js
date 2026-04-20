/**
 * FPI Minecraft Bot — Mineflayer bot with TCP bridge to Python FPI agent.
 *
 * Connects to a Minecraft server and exposes game state / action execution
 * over a TCP socket (newline-delimited JSON) on port 3001.
 *
 * Usage:
 *   node bot.js [--host localhost] [--port 25565] [--username FPI_Agent] [--bridge-port 3001]
 */

const mineflayer = require('mineflayer');
const net = require('net');
const { Vec3 } = require('vec3');

// ---------------------------------------------------------------------------
// CLI args
// ---------------------------------------------------------------------------
const args = parseArgs(process.argv.slice(2));
const MC_HOST = args.host || 'localhost';
const MC_PORT = parseInt(args.port || '25565', 10);
const MC_USERNAME = args.username || 'FPI_Agent';
const BRIDGE_PORT = parseInt(args['bridge-port'] || '3001', 10);
const MC_VERSION = args.version || '1.20.4';

// How many game ticks an action persists before we clear controls and reply.
const ACTION_DURATION_TICKS = parseInt(args['action-ticks'] || '4', 10);

// ---------------------------------------------------------------------------
// Block categories (used for terrain composition encoding)
// ---------------------------------------------------------------------------
const BLOCK_CATEGORIES = {
  air: new Set(['air', 'cave_air', 'void_air']),
  stone: new Set([
    'stone', 'cobblestone', 'granite', 'diorite', 'andesite',
    'deepslate', 'cobbled_deepslate', 'sandstone', 'red_sandstone',
    'smooth_stone', 'mossy_cobblestone', 'stone_bricks',
  ]),
  dirt: new Set([
    'dirt', 'grass_block', 'podzol', 'mycelium', 'coarse_dirt',
    'rooted_dirt', 'mud', 'clay', 'gravel', 'sand', 'red_sand',
    'farmland', 'dirt_path',
  ]),
  wood: new Set([
    'oak_log', 'spruce_log', 'birch_log', 'jungle_log', 'acacia_log',
    'dark_oak_log', 'mangrove_log', 'cherry_log',
    'oak_planks', 'spruce_planks', 'birch_planks', 'jungle_planks',
    'acacia_planks', 'dark_oak_planks', 'mangrove_planks', 'cherry_planks',
    'oak_leaves', 'spruce_leaves', 'birch_leaves', 'jungle_leaves',
    'acacia_leaves', 'dark_oak_leaves', 'mangrove_leaves', 'cherry_leaves',
    'azalea_leaves', 'flowering_azalea_leaves',
  ]),
  water: new Set(['water', 'ice', 'packed_ice', 'blue_ice', 'frosted_ice']),
  ore: new Set([
    'coal_ore', 'iron_ore', 'gold_ore', 'diamond_ore', 'emerald_ore',
    'lapis_ore', 'redstone_ore', 'copper_ore',
    'deepslate_coal_ore', 'deepslate_iron_ore', 'deepslate_gold_ore',
    'deepslate_diamond_ore', 'deepslate_emerald_ore', 'deepslate_lapis_ore',
    'deepslate_redstone_ore', 'deepslate_copper_ore', 'nether_gold_ore',
    'nether_quartz_ore', 'ancient_debris',
  ]),
  danger: new Set([
    'lava', 'fire', 'soul_fire', 'magma_block', 'cactus',
    'sweet_berry_bush', 'wither_rose', 'pointed_dripstone',
  ]),
  // "other" is the default — anything not in the above categories
};

function categorizeBlock(name) {
  for (const [cat, names] of Object.entries(BLOCK_CATEGORIES)) {
    if (names.has(name)) return cat;
  }
  return 'other';
}

// ---------------------------------------------------------------------------
// Hostile / passive entity classification
// ---------------------------------------------------------------------------
const HOSTILE_MOBS = new Set([
  'zombie', 'skeleton', 'creeper', 'spider', 'cave_spider', 'enderman',
  'witch', 'slime', 'phantom', 'drowned', 'husk', 'stray', 'pillager',
  'vindicator', 'evoker', 'ravager', 'vex', 'blaze', 'ghast',
  'magma_cube', 'wither_skeleton', 'piglin_brute', 'warden',
  'zombified_piglin', 'hoglin', 'zoglin', 'guardian', 'elder_guardian',
  'shulker', 'silverfish', 'endermite',
]);

const PASSIVE_MOBS = new Set([
  'cow', 'pig', 'sheep', 'chicken', 'horse', 'donkey', 'mule',
  'rabbit', 'mooshroom', 'goat', 'frog', 'axolotl', 'turtle',
  'bee', 'cat', 'wolf', 'fox', 'panda', 'parrot', 'dolphin',
  'squid', 'glow_squid', 'cod', 'salmon', 'tropical_fish', 'pufferfish',
  'villager', 'wandering_trader', 'sniffer', 'camel', 'allay',
  'strider', 'llama', 'trader_llama', 'bat', 'ocelot', 'iron_golem',
  'snow_golem',
]);

// Map hostile mob types to index (0-3) for the 4 type bases
const HOSTILE_TYPE_MAP = { zombie: 0, skeleton: 1, spider: 2, creeper: 3 };
// Map passive mob types to index (0-3)
const PASSIVE_TYPE_MAP = { cow: 0, pig: 1, sheep: 2, chicken: 3 };

function getEntityTypeIndex(name, typeMap) {
  if (name in typeMap) return typeMap[name];
  // Hash unknown types to 0-3
  let h = 0;
  for (let i = 0; i < name.length; i++) h = (h * 31 + name.charCodeAt(i)) | 0;
  return Math.abs(h) % 4;
}

// ---------------------------------------------------------------------------
// Milestone event tracking (reward shaping)
// ---------------------------------------------------------------------------
let milestoneCounts = {
  items_collected: 0,
  blocks_broken: 0,
  mobs_killed: {},   // { "zombie": 1, "cow": 2, ... }
};

// Track entities we've recently attacked so we can attribute kills
const recentlyAttacked = new Map(); // entityId -> mob name

// ---------------------------------------------------------------------------
// Create Mineflayer bot
// ---------------------------------------------------------------------------
let bot;
let botReady = false;
let pendingRespawn = false;

function createBot() {
  bot = mineflayer.createBot({
    host: MC_HOST,
    port: MC_PORT,
    username: MC_USERNAME,
    version: MC_VERSION,
    auth: 'offline',
  });

  bot.on('spawn', () => {
    botReady = true;
    pendingRespawn = false;
    console.log(`[bot] Spawned at ${bot.entity.position}`);
  });

  bot.on('death', () => {
    console.log('[bot] Died. Will respawn.');
    pendingRespawn = true;
  });

  // Milestone event listeners
  bot.on('playerCollect', (collector, collected) => {
    if (collector === bot.entity) {
      milestoneCounts.items_collected++;
    }
  });

  bot.on('diggingCompleted', (block) => {
    milestoneCounts.blocks_broken++;
  });

  // Kill attribution: when an entity we attacked disappears, count it as a kill
  bot.on('entityGone', (entity) => {
    const name = recentlyAttacked.get(entity.id);
    if (name) {
      milestoneCounts.mobs_killed[name] = (milestoneCounts.mobs_killed[name] || 0) + 1;
      recentlyAttacked.delete(entity.id);
    }
  });

  bot.on('error', (err) => {
    console.error('[bot] Error:', err.message);
  });

  bot.on('kicked', (reason) => {
    console.error('[bot] Kicked:', reason);
    process.exit(1);
  });

  bot.on('end', () => {
    console.log('[bot] Disconnected.');
    botReady = false;
  });
}

// ---------------------------------------------------------------------------
// Game state collection
// ---------------------------------------------------------------------------
function scanNearbyBlocks(radius) {
  const counts = { air: 0, stone: 0, dirt: 0, wood: 0, water: 0, ore: 0, danger: 0, other: 0 };
  let total = 0;

  const pos = bot.entity.position.floored();
  for (let dx = -radius; dx <= radius; dx++) {
    for (let dy = -radius; dy <= radius; dy++) {
      for (let dz = -radius; dz <= radius; dz++) {
        const block = bot.blockAt(pos.offset(dx, dy, dz));
        if (block) {
          const cat = categorizeBlock(block.name);
          counts[cat]++;
        }
        total++;
      }
    }
  }

  // Normalize to ratios
  const ratios = {};
  for (const [cat, count] of Object.entries(counts)) {
    ratios[cat] = total > 0 ? count / total : 0;
  }
  return ratios;
}

function getNearbyEntities(maxDist) {
  const entities = Object.values(bot.entities);
  const pos = bot.entity.position;

  let nearestHostile = null;
  let nearestHostileDist = Infinity;
  let nearestPassive = null;
  let nearestPassiveDist = Infinity;

  for (const entity of entities) {
    if (entity === bot.entity) continue;
    if (!entity.position) continue;

    const dist = pos.distanceTo(entity.position);
    if (dist > maxDist) continue;

    const name = entity.name || entity.displayName || '';
    const nameLower = name.toLowerCase();

    if (HOSTILE_MOBS.has(nameLower)) {
      if (dist < nearestHostileDist) {
        nearestHostileDist = dist;
        nearestHostile = { name: nameLower, distance: dist };
      }
    } else if (PASSIVE_MOBS.has(nameLower)) {
      if (dist < nearestPassiveDist) {
        nearestPassiveDist = dist;
        nearestPassive = { name: nameLower, distance: dist };
      }
    }
  }

  return { hostile: nearestHostile, passive: nearestPassive };
}

function summarizeInventory() {
  const inv = bot.inventory;
  let slotsUsed = 0;
  let hasWeapon = false;
  let hasFood = false;
  let hasWood = false;
  let hasTool = false;

  const weaponNames = new Set([
    'wooden_sword', 'stone_sword', 'iron_sword', 'golden_sword',
    'diamond_sword', 'netherite_sword', 'bow', 'crossbow', 'trident',
  ]);
  const toolNames = new Set([
    'wooden_pickaxe', 'stone_pickaxe', 'iron_pickaxe', 'golden_pickaxe',
    'diamond_pickaxe', 'netherite_pickaxe',
    'wooden_axe', 'stone_axe', 'iron_axe', 'golden_axe',
    'diamond_axe', 'netherite_axe',
    'wooden_shovel', 'stone_shovel', 'iron_shovel', 'golden_shovel',
    'diamond_shovel', 'netherite_shovel',
    'wooden_hoe', 'stone_hoe', 'iron_hoe', 'golden_hoe',
    'diamond_hoe', 'netherite_hoe',
  ]);
  const woodNames = new Set([
    'oak_log', 'spruce_log', 'birch_log', 'jungle_log', 'acacia_log',
    'dark_oak_log', 'mangrove_log', 'cherry_log',
    'oak_planks', 'spruce_planks', 'birch_planks', 'jungle_planks',
    'acacia_planks', 'dark_oak_planks', 'mangrove_planks', 'cherry_planks',
    'stick',
  ]);

  for (const item of inv.items()) {
    slotsUsed++;
    const name = item.name;
    if (weaponNames.has(name)) hasWeapon = true;
    if (toolNames.has(name)) hasTool = true;
    if (woodNames.has(name)) hasWood = true;
    if (item.name.includes('apple') || item.name.includes('bread') ||
        item.name.includes('cooked') || item.name.includes('steak') ||
        item.name.includes('porkchop') || item.name.includes('mutton') ||
        item.name.includes('chicken') || item.name.includes('rabbit') ||
        item.name.includes('cod') || item.name.includes('salmon') ||
        item.name.includes('potato') || item.name.includes('carrot') ||
        item.name.includes('beetroot') || item.name.includes('melon') ||
        item.name.includes('berries') || item.name.includes('cookie') ||
        item.name.includes('pie') || item.name.includes('cake') ||
        item.name.includes('mushroom_stew') || item.name.includes('golden_carrot')) {
      hasFood = true;
    }
  }

  return {
    slots_used: slotsUsed,
    has_weapon: hasWeapon,
    has_food: hasFood,
    has_wood: hasWood,
    has_tool: hasTool,
  };
}

function getState() {
  const pos = bot.entity.position;
  const blockBelow = bot.blockAt(pos.offset(0, -1, 0));
  const blockAt = bot.blockAt(pos.floored());

  // Snapshot milestones and reset counters
  const milestones = {
    items_collected: milestoneCounts.items_collected,
    blocks_broken: milestoneCounts.blocks_broken,
    mobs_killed: { ...milestoneCounts.mobs_killed },
  };
  milestoneCounts.items_collected = 0;
  milestoneCounts.blocks_broken = 0;
  milestoneCounts.mobs_killed = {};

  return {
    health: bot.health,
    food: bot.food,
    food_saturation: bot.foodSaturation,
    xp_level: bot.experience.level,
    xp_points: bot.experience.points,
    position: { x: pos.x, y: pos.y, z: pos.z },
    yaw: bot.entity.yaw,
    pitch: bot.entity.pitch,
    on_ground: bot.entity.onGround,
    is_in_water: bot.entity.isInWater || false,
    is_raining: bot.isRaining,
    time_of_day: bot.time.timeOfDay,
    light_level: blockAt ? (blockAt.light || 0) : 0,
    altitude: pos.y,
    block_composition: scanNearbyBlocks(4),
    entities: getNearbyEntities(32),
    inventory: summarizeInventory(),
    alive: bot.health > 0 && !pendingRespawn,
    milestones,
  };
}

// ---------------------------------------------------------------------------
// Action execution
// ---------------------------------------------------------------------------
function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

function waitTicks(ticks) {
  // Each game tick = 50ms. Use setTimeout for reliability.
  return sleep(ticks * 50);
}

async function executeAction(actionId) {
  // Clear previous controls
  bot.clearControlStates();

  switch (actionId) {
    case 0: // Forward
      bot.setControlState('forward', true);
      break;
    case 1: // Backward
      bot.setControlState('back', true);
      break;
    case 2: // Strafe left
      bot.setControlState('left', true);
      break;
    case 3: // Strafe right
      bot.setControlState('right', true);
      break;
    case 4: // Jump
      bot.setControlState('jump', true);
      break;
    case 5: // Forward + jump
      bot.setControlState('forward', true);
      bot.setControlState('jump', true);
      break;
    case 6: // Sprint forward
      bot.setControlState('forward', true);
      bot.setControlState('sprint', true);
      break;
    case 7: // Look left 45 deg
      await bot.look(bot.entity.yaw + Math.PI / 4, bot.entity.pitch);
      break;
    case 8: // Look right 45 deg
      await bot.look(bot.entity.yaw - Math.PI / 4, bot.entity.pitch);
      break;
    case 9: // Look up 30 deg
      await bot.look(bot.entity.yaw, Math.max(-Math.PI / 2, bot.entity.pitch - Math.PI / 6));
      break;
    case 10: // Look down 30 deg
      await bot.look(bot.entity.yaw, Math.min(Math.PI / 2, bot.entity.pitch + Math.PI / 6));
      break;
    case 11: { // Attack nearest living mob or swing arm (punch)
      const nearestMob = bot.nearestEntity(e => {
        if (e === bot.entity) return false;
        if (!e.position) return false;
        // Only attack living mobs (hostile or passive), not items/arrows/etc
        const name = (e.name || '').toLowerCase();
        if (!HOSTILE_MOBS.has(name) && !PASSIVE_MOBS.has(name)) return false;
        const dist = bot.entity.position.distanceTo(e.position);
        return dist < 4.0;
      });
      if (nearestMob) {
        try {
          await bot.lookAt(nearestMob.position.offset(0, nearestMob.height * 0.5, 0));
          await bot.attack(nearestMob);
          recentlyAttacked.set(nearestMob.id, (nearestMob.name || '').toLowerCase());
        } catch (_) {}
      } else {
        // Swing arm (punch) — non-blocking
        try { bot.swingArm(); } catch (_) {}
      }
      break;
    }
    case 12: // Idle / no-op
      break;
    case 13: { // Use item (eat food / place block)
      try { await bot.activateItem(); } catch (_) {}
      break;
    }
    case 14: { // Select next hotbar slot
      const current = bot.quickBarSlot;
      bot.setQuickBarSlot((current + 1) % 9);
      break;
    }
    case 15: { // Select prev hotbar slot
      const current = bot.quickBarSlot;
      bot.setQuickBarSlot((current + 8) % 9);
      break;
    }
    case 16: { // Craft planks (from any log in inventory)
      try {
        const logItem = bot.inventory.items().find(i => i.name.includes('_log'));
        if (logItem) {
          const recipe = bot.recipesFor(logItem.type === bot.registry.itemsByName.oak_log?.id
            ? bot.registry.itemsByName.oak_planks?.id
            : bot.registry.itemsByName.oak_planks?.id);
          if (recipe && recipe.length > 0) {
            await bot.craft(recipe[0], 1);
          }
        }
      } catch (_) {}
      break;
    }
    case 17: { // Craft sticks or wooden pickaxe
      try {
        const stickId = bot.registry.itemsByName.stick?.id;
        const pickId = bot.registry.itemsByName.wooden_pickaxe?.id;
        // Try pickaxe first (higher value), fall back to sticks
        let recipe = pickId ? bot.recipesFor(pickId) : [];
        if (!recipe || recipe.length === 0) {
          recipe = stickId ? bot.recipesFor(stickId) : [];
        }
        if (recipe && recipe.length > 0) {
          await bot.craft(recipe[0], 1);
        }
      } catch (_) {}
      break;
    }
    case 18: { // Mine block directly in front (macro-action)
      // Compute the block the bot is looking at, ~1.5 blocks ahead at eye level
      const yaw = bot.entity.yaw;
      const pitch = bot.entity.pitch;
      const eyePos = bot.entity.position.offset(0, bot.entity.height, 0);
      const lookDir = new Vec3(
        -Math.sin(yaw) * Math.cos(pitch),
        -Math.sin(pitch),
        -Math.cos(yaw) * Math.cos(pitch)
      );
      const targetPos = eyePos.plus(lookDir.scaled(1.5)).floored();
      const block = bot.blockAt(targetPos);
      if (block && block.name !== 'air' && block.name !== 'bedrock') {
        try {
          await bot.dig(block);
        } catch (_) {}
      } else {
        // No minable block ahead — try the block at feet level in front
        const feetTarget = bot.entity.position.plus(
          new Vec3(-Math.sin(yaw), 0, -Math.cos(yaw))
        ).floored();
        const feetBlock = bot.blockAt(feetTarget);
        if (feetBlock && feetBlock.name !== 'air' && feetBlock.name !== 'bedrock') {
          try {
            await bot.dig(feetBlock);
          } catch (_) {}
        }
      }
      break;
    }
    case 19: { // FIGHT: approach nearest mob, face it, and attack with hit cooldown
      const target = bot.nearestEntity(e => {
        if (e === bot.entity || !e.position) return false;
        const name = (e.name || '').toLowerCase();
        return HOSTILE_MOBS.has(name) || PASSIVE_MOBS.has(name);
      });
      if (target) {
        const dist = bot.entity.position.distanceTo(target.position);
        if (dist > 4.0) {
          // Walk toward the mob
          try {
            await bot.lookAt(target.position.offset(0, target.height * 0.5, 0));
          } catch (_) {}
          bot.setControlState('forward', true);
          bot.setControlState('sprint', dist > 8);
          // Walk for up to 2 seconds or until in range
          const walkStart = Date.now();
          while (Date.now() - walkStart < 2000) {
            await sleep(100);
            if (!target.isValid) break;
            const d = bot.entity.position.distanceTo(target.position);
            if (d <= 3.5) break;
            try {
              await bot.lookAt(target.position.offset(0, target.height * 0.5, 0));
            } catch (_) {}
          }
          bot.clearControlStates();
        }
        // Attack loop: hit 3 times with attack cooldown (~0.6s between hits)
        for (let i = 0; i < 3; i++) {
          if (!target.isValid) break;
          const d = bot.entity.position.distanceTo(target.position);
          if (d > 5.0) break;
          try {
            await bot.lookAt(target.position.offset(0, target.height * 0.5, 0));
            await bot.attack(target);
            recentlyAttacked.set(target.id, (target.name || '').toLowerCase());
          } catch (_) { break; }
          await sleep(600); // Wait for attack cooldown
        }
        bot.clearControlStates();
      }
      break;
    }
    case 20: { // MINE ORE: find and mine the nearest visible ore block
      const oreNames = BLOCK_CATEGORIES.ore;
      const pos = bot.entity.position.floored();
      let bestBlock = null;
      let bestDist = Infinity;
      // Scan within 8 blocks for ore
      for (let dx = -8; dx <= 8; dx++) {
        for (let dy = -4; dy <= 4; dy++) {
          for (let dz = -8; dz <= 8; dz++) {
            const block = bot.blockAt(pos.offset(dx, dy, dz));
            if (block && oreNames.has(block.name)) {
              const d = Math.sqrt(dx*dx + dy*dy + dz*dz);
              if (d < bestDist) {
                bestDist = d;
                bestBlock = block;
              }
            }
          }
        }
      }
      if (bestBlock) {
        // Walk toward ore if needed
        if (bestDist > 4.5) {
          try {
            await bot.lookAt(bestBlock.position.offset(0.5, 0.5, 0.5));
          } catch (_) {}
          bot.setControlState('forward', true);
          const walkStart = Date.now();
          while (Date.now() - walkStart < 3000) {
            await sleep(100);
            const d = bot.entity.position.distanceTo(bestBlock.position);
            if (d <= 4.0) break;
            try {
              await bot.lookAt(bestBlock.position.offset(0.5, 0.5, 0.5));
            } catch (_) {}
          }
          bot.clearControlStates();
        }
        // Mine the ore
        try {
          await bot.dig(bestBlock);
        } catch (_) {}
      }
      break;
    }
    default:
      console.warn(`[bot] Unknown action: ${actionId}`);
  }

  // Hold control states for action_duration ticks (look/attack/craft are instant)
  if (actionId <= 6) {
    await waitTicks(ACTION_DURATION_TICKS);
    bot.clearControlStates();
  } else {
    // Brief pause for non-movement actions
    await waitTicks(ACTION_DURATION_TICKS);
  }
}

// ---------------------------------------------------------------------------
// TCP Bridge Server
// ---------------------------------------------------------------------------
function startBridge() {
  const server = net.createServer((socket) => {
    console.log('[bridge] Python client connected.');
    let buffer = '';

    socket.on('data', (data) => {
      buffer += data.toString();
      const lines = buffer.split('\n');
      buffer = lines.pop(); // Keep incomplete line in buffer

      for (const line of lines) {
        if (!line.trim()) continue;
        handleMessage(socket, line.trim());
      }
    });

    socket.on('close', () => {
      console.log('[bridge] Python client disconnected.');
    });

    socket.on('error', (err) => {
      console.error('[bridge] Socket error:', err.message);
    });
  });

  server.listen(BRIDGE_PORT, () => {
    console.log(`[bridge] TCP bridge listening on port ${BRIDGE_PORT}`);
  });
}

async function handleMessage(socket, rawMsg) {
  let msg;
  try {
    msg = JSON.parse(rawMsg);
  } catch (e) {
    send(socket, { type: 'error', message: 'Invalid JSON' });
    return;
  }

  if (!botReady) {
    send(socket, { type: 'error', message: 'Bot not ready' });
    return;
  }

  switch (msg.cmd) {
    case 'get_state':
      send(socket, { type: 'state', ...getState() });
      break;

    case 'action':
      try {
        await executeAction(msg.id);
        send(socket, { type: 'state', ...getState() });
      } catch (err) {
        send(socket, { type: 'error', message: err.message });
      }
      break;

    case 'respawn':
      if (pendingRespawn) {
        try {
          bot.chat('/kill'); // Force respawn if stuck
        } catch (_) {}
        // Wait a bit for respawn
        await sleep(2000);
      }
      send(socket, { type: 'state', ...getState() });
      break;

    case 'setup_curriculum': {
      // Build a flat pen with walls, one tree, one zombie, and starter items.
      // Requires op permissions (see setup.sh ops.json generation).
      console.log('[bot] Setting up curriculum environment...');
      const cmds = [
        // Disable natural spawns and freeze time
        '/gamerule doMobSpawning false',
        '/gamerule doDaylightCycle false',
        '/time set day',
        '/difficulty normal',
        // Clear existing mobs
        '/kill @e[type=!player]',
        // Flat stone platform 24x24 centered on bot
        '/fill ~-12 ~-1 ~-12 ~12 ~-1 ~12 stone replace',
        // Clear air above
        '/fill ~-12 ~0 ~-12 ~12 ~5 ~12 air replace',
        // Build bedrock walls (4 sides, 4 blocks high)
        '/fill ~-13 ~-1 ~-13 ~13 ~3 ~-13 bedrock',
        '/fill ~-13 ~-1 ~13 ~13 ~3 ~13 bedrock',
        '/fill ~-13 ~-1 ~-13 ~-13 ~3 ~13 bedrock',
        '/fill ~13 ~-1 ~-13 ~13 ~3 ~13 bedrock',
        // Place a tree (trunk + leaves)
        '/setblock ~5 ~0 ~5 oak_log',
        '/setblock ~5 ~1 ~5 oak_log',
        '/setblock ~5 ~2 ~5 oak_log',
        '/setblock ~5 ~3 ~5 oak_log',
        '/setblock ~4 ~3 ~5 oak_leaves[persistent=true]',
        '/setblock ~6 ~3 ~5 oak_leaves[persistent=true]',
        '/setblock ~5 ~3 ~4 oak_leaves[persistent=true]',
        '/setblock ~5 ~3 ~6 oak_leaves[persistent=true]',
        '/setblock ~5 ~4 ~5 oak_leaves[persistent=true]',
        '/setblock ~4 ~4 ~5 oak_leaves[persistent=true]',
        '/setblock ~6 ~4 ~5 oak_leaves[persistent=true]',
        '/setblock ~5 ~4 ~4 oak_leaves[persistent=true]',
        '/setblock ~5 ~4 ~6 oak_leaves[persistent=true]',
        // Spawn one zombie
        '/summon zombie ~-5 ~1 ~-5',
        // State seeding: give starter items
        `/give ${MC_USERNAME} oak_log 4`,
        `/give ${MC_USERNAME} apple 3`,
        `/give ${MC_USERNAME} wooden_sword 1`,
      ];
      for (const cmd of cmds) {
        try {
          bot.chat(cmd);
        } catch (_) {}
        await sleep(150);
      }
      // Wait for world changes to settle
      await sleep(2000);
      console.log('[bot] Curriculum setup complete.');
      send(socket, { type: 'state', ...getState() });
      break;
    }

    case 'disconnect':
      send(socket, { type: 'ack' });
      socket.end();
      break;

    default:
      send(socket, { type: 'error', message: `Unknown command: ${msg.cmd}` });
  }
}

function send(socket, obj) {
  try {
    socket.write(JSON.stringify(obj) + '\n');
  } catch (e) {
    console.error('[bridge] Failed to send:', e.message);
  }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
function parseArgs(argv) {
  const result = {};
  for (let i = 0; i < argv.length; i++) {
    if (argv[i].startsWith('--')) {
      const key = argv[i].slice(2);
      const val = argv[i + 1] && !argv[i + 1].startsWith('--') ? argv[i + 1] : 'true';
      result[key] = val;
      if (val !== 'true') i++;
    }
  }
  return result;
}

// ---------------------------------------------------------------------------
// Start
// ---------------------------------------------------------------------------
console.log(`[bot] Connecting to Minecraft server at ${MC_HOST}:${MC_PORT} as ${MC_USERNAME} (version ${MC_VERSION})`);
createBot();
startBridge();
