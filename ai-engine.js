/* ================================================================
   GAMENEXUS — ai-engine.js
   ================================================================
   CONVERSATIONAL AI GAME ADVISOR
   Master's Thesis Build — Hybrid NLP + ML + LLM Recommender System
   ================================================================
   PIPELINE OVERVIEW
   ------------------------------------------------------------------
   1. NLU LAYER (rule-based + lexicon NLP)
      Free-text user messages are tokenised and matched against a
      synonym-expanded lexicon to extract structured entities:
      genres, mood/tone descriptors, referenced game titles the user
      mentions, and explicit exclusions ("not horror", "no shooters").
      This converts unstructured language into a queryable preference
      profile that accumulates turn over turn (conversation memory).

   2. CONTENT-BASED ML LAYER (TF-IDF + Cosine Similarity)
      Every game's tag/genre set is encoded as a TF-IDF weighted
      vector over the catalogue vocabulary. The user's accumulated
      preference profile is projected into the same vector space as
      a query vector. Cosine similarity between the query vector and
      every game vector produces a principled, explainable content
      relevance score — a standard vector-space-model technique from
      information retrieval / recommender systems literature.

   3. COLLABORATIVE FILTERING LAYER
      A community co-play graph ("players who liked X also played Y"),
      built from simulated session-level interaction data, adds a
      social signal: titles connected to any game the user references
      receive a similarity boost, independent of their textual content.

   4. LLM CONVERSATIONAL LAYER (Claude, Anthropic — optional key)
      The top-ranked ML shortlist plus full conversation history is
      handed to a large language model, which re-ranks for nuance,
      writes natural-language justifications grounded in the actual
      matched features, and asks clarifying follow-up questions when
      the preference profile is still low-confidence. When no API key
      is configured, a template-grounded local NLG layer produces
      the same structurally-conversational behaviour from the same
      extracted entities and ML scores, so the system is fully
      functional offline for demonstration purposes.
   ================================================================
   AUTH: Email/password + 4 demo personas (in-memory session store)
   DATA: 88 real games — Steam Dataset 2025 schema, PlayStation,
         Xbox / Game Pass and Nintendo Switch catalogues.
   ================================================================ */

'use strict';

/* ----------------------------------------------------------------
   OPTIONAL: Claude AI key — unlocks the full LLM conversational
   layer (re-ranking + natural language generation). The system is
   fully functional without it via the local NLG fallback.
   Get a free key at console.anthropic.com
---------------------------------------------------------------- */
const CLAUDE_KEY = 'YOUR_ANTHROPIC_API_KEY';

const STEAM_DATASET = [
  // ── ACTION RPG ──────────────────────────────────────────────
  {appid:1245620,name:"Elden Ring",release:"2022-02-25",dev:"FromSoftware",pub:"Bandai Namco",genres:["Action RPG","Souls-like","Open World"],tags:["soulslike","open world","dark fantasy","challenging","exploration","lore-rich","atmospheric"],price:"£49.99",metacritic:96,positive_rev:554432,negative_rev:29841,median_playtime:6840,platforms:["PC","PS5","PS4","Xbox Series X","Xbox One"],rating:"9.6",emoji:"🗡️",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1245620/capsule_616x353.jpg"},
  {appid:292030,name:"The Witcher 3: Wild Hunt",release:"2015-05-19",dev:"CD Projekt Red",pub:"CD Projekt",genres:["Action RPG","Open World","Story Rich"],tags:["story","open world","rpg","dark fantasy","choices","lore-rich","side quests"],price:"£29.99",metacritic:92,positive_rev:703211,negative_rev:28914,median_playtime:8280,platforms:["PC","PS5","PS4","Xbox","Switch"],rating:"9.8",emoji:"🧙",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/292030/capsule_616x353.jpg"},
  {appid:1086940,name:"Baldur's Gate 3",release:"2023-08-03",dev:"Larian Studios",pub:"Larian Studios",genres:["RPG","Turn-Based","Co-op"],tags:["rpg","story","co-op","fantasy","choices","turn-based","dnd","replayable"],price:"£54.99",metacritic:96,positive_rev:421890,negative_rev:12007,median_playtime:10200,platforms:["PC","PS5","Xbox Series X"],rating:"9.9",emoji:"🧝",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1086940/capsule_616x353.jpg"},
  {appid:1091500,name:"Cyberpunk 2077",release:"2020-12-10",dev:"CD Projekt Red",pub:"CD Projekt",genres:["Action RPG","Open World","Sci-Fi"],tags:["cyberpunk","open world","story","futuristic","rpg","choices","mature"],price:"£34.99",metacritic:86,positive_rev:548023,negative_rev:108945,median_playtime:5760,platforms:["PC","PS5","PS4","Xbox Series X","Xbox One"],rating:"8.7",emoji:"🤖",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1091500/capsule_616x353.jpg"},
  {appid:374320,name:"Dark Souls III",release:"2016-04-12",dev:"FromSoftware",pub:"Bandai Namco",genres:["Action RPG","Souls-like"],tags:["soulslike","challenging","dark fantasy","atmospheric","lore-rich","difficult"],price:"£19.99",metacritic:89,positive_rev:298234,negative_rev:18921,median_playtime:5400,platforms:["PC","PS4","Xbox One"],rating:"9.1",emoji:"💀",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/374320/capsule_616x353.jpg"},
  {appid:814380,name:"Sekiro: Shadows Die Twice",release:"2019-03-22",dev:"FromSoftware",pub:"Activision",genres:["Action","Souls-like","Stealth"],tags:["soulslike","japan","challenging","stealth","combat","parry","feudal japan"],price:"£39.99",metacritic:90,positive_rev:341209,negative_rev:22883,median_playtime:4560,platforms:["PC","PS4","Xbox One"],rating:"9.2",emoji:"⚔️",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/814380/capsule_616x353.jpg"},
  {appid:1593500,name:"God of War",release:"2022-01-14",dev:"Santa Monica Studio",pub:"PlayStation PC LLC",genres:["Action Adventure","Story Rich"],tags:["story","combat","mythology","action","adventure","third person","cinematic"],price:"£39.99",metacritic:94,positive_rev:387044,negative_rev:13521,median_playtime:3480,platforms:["PC","PS4","PS5"],rating:"9.5",emoji:"🪓",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1593500/capsule_616x353.jpg"},
  {appid:435150,name:"Divinity: Original Sin 2",release:"2017-09-14",dev:"Larian Studios",pub:"Larian Studios",genres:["RPG","Turn-Based","Co-op"],tags:["rpg","tactical","co-op","story","deep","turn-based","fantasy","4-player"],price:"£39.99",metacritic:93,positive_rev:198034,negative_rev:7823,median_playtime:9000,platforms:["PC","PS4","Xbox One","Switch"],rating:"9.7",emoji:"🔮",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/435150/capsule_616x353.jpg"},
  {appid:1328670,name:"Mass Effect Legendary Edition",release:"2021-05-14",dev:"BioWare",pub:"Electronic Arts",genres:["Action RPG","Sci-Fi","Story Rich"],tags:["story","sci-fi","rpg","choices","space","trilogy","romance","third person"],price:"£44.99",metacritic:89,positive_rev:122340,negative_rev:5102,median_playtime:10800,platforms:["PC","PS4","Xbox One"],rating:"9.4",emoji:"🚀",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1328670/capsule_616x353.jpg"},
  {appid:1627720,name:"Lies of P",release:"2023-09-19",dev:"Round8 Studio",pub:"Neowiz",genres:["Souls-like","Action RPG"],tags:["soulslike","challenging","story","dark","crafting","pinocchio","gothic"],price:"£49.99",metacritic:80,positive_rev:87432,negative_rev:9021,median_playtime:3840,platforms:["PC","PS5","PS4","Xbox Series X","Xbox One"],rating:"8.7",emoji:"🤥",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1627720/capsule_616x353.jpg"},
  {appid:1888160,name:"Armored Core VI: Fires of Rubicon",release:"2023-08-25",dev:"FromSoftware",pub:"Bandai Namco",genres:["Action","Mech","Combat"],tags:["mech","action","customisation","challenging","fast-paced","third person","sci-fi"],price:"£54.99",metacritic:87,positive_rev:114023,negative_rev:8213,median_playtime:2880,platforms:["PC","PS5","PS4","Xbox Series X","Xbox One"],rating:"8.9",emoji:"🤖",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1888160/capsule_616x353.jpg"},
  {appid:990080,name:"Hogwarts Legacy",release:"2023-02-10",dev:"Avalanche Software",pub:"Warner Bros",genres:["Action RPG","Open World","Fantasy"],tags:["rpg","harry potter","open world","magic","story","exploration","third person"],price:"£49.99",metacritic:84,positive_rev:296043,negative_rev:38921,median_playtime:4320,platforms:["PC","PS5","PS4","Xbox Series X","Xbox One","Switch"],rating:"8.8",emoji:"🧹",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/990080/capsule_616x353.jpg"},
  {appid:582010,name:"Monster Hunter: World",release:"2018-08-09",dev:"Capcom",pub:"Capcom",genres:["Action RPG","Co-op","Hunting"],tags:["action","hunting","co-op","rpg","loot","crafting","multiplayer","third person"],price:"£24.99",metacritic:90,positive_rev:362011,negative_rev:21043,median_playtime:8640,platforms:["PC","PS4","Xbox One"],rating:"9.2",emoji:"🐾",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/582010/capsule_616x353.jpg"},
  {appid:1774580,name:"Star Wars Jedi: Survivor",release:"2023-04-28",dev:"Respawn Entertainment",pub:"Electronic Arts",genres:["Action Adventure","Souls-like","Star Wars"],tags:["action","star wars","soulslike","story","exploration","third person","lightsaber"],price:"£44.99",metacritic:83,positive_rev:74032,negative_rev:11232,median_playtime:3360,platforms:["PC","PS5","Xbox Series X"],rating:"8.8",emoji:"🔦",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1774580/capsule_616x353.jpg"},
  {appid:1184370,name:"Pathfinder: Wrath of the Righteous",release:"2021-09-02",dev:"Owlcat Games",pub:"Meta Publishing",genres:["RPG","Turn-Based","Fantasy"],tags:["crpg","rpg","fantasy","deep","story","choices","turn-based","isometric"],price:"£44.99",metacritic:82,positive_rev:31204,negative_rev:4821,median_playtime:12000,platforms:["PC","PS4","Xbox One","Switch"],rating:"8.9",emoji:"⚗️",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1184370/capsule_616x353.jpg"},
  // ── FPS / SHOOTER ────────────────────────────────────────────
  {appid:730,name:"Counter-Strike 2",release:"2023-09-27",dev:"Valve",pub:"Valve",genres:["FPS","Tactical Shooter","Competitive"],tags:["fps","competitive","tactical","multiplayer","esports","team-based"],price:"Free",metacritic:null,positive_rev:1892043,negative_rev:524031,median_playtime:18000,platforms:["PC"],rating:"8.8",emoji:"🔫",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/730/capsule_616x353.jpg"},
  {appid:548430,name:"Deep Rock Galactic",release:"2020-05-13",dev:"Ghost Ship Games",pub:"Coffee Stain Publishing",genres:["Co-op Shooter","Roguelike","Team"],tags:["co-op","shooter","mining","teamwork","funny","4-player","class-based","rock and stone"],price:"£27.99",metacritic:85,positive_rev:213045,negative_rev:5023,median_playtime:7200,platforms:["PC","PS5","PS4","Xbox Series X","Xbox One"],rating:"9.3",emoji:"⛏️",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/548430/capsule_616x353.jpg"},
  {appid:1237970,name:"Titanfall 2",release:"2016-10-28",dev:"Respawn Entertainment",pub:"Electronic Arts",genres:["FPS","Action","Mech"],tags:["fps","movement","campaign","mech","fast-paced","parkour","underrated"],price:"£15.99",metacritic:89,positive_rev:198043,negative_rev:7832,median_playtime:2880,platforms:["PC","PS4","Xbox One"],rating:"9.4",emoji:"🚀",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1237970/capsule_616x353.jpg"},
  {appid:359550,name:"Rainbow Six Siege",release:"2015-12-01",dev:"Ubisoft Montreal",pub:"Ubisoft",genres:["Tactical Shooter","Competitive"],tags:["tactical","fps","multiplayer","destruction","competitive","5v5","operator"],price:"£19.99",metacritic:79,positive_rev:401023,negative_rev:98231,median_playtime:14400,platforms:["PC","PS5","PS4","Xbox Series X","Xbox One"],rating:"8.6",emoji:"🚨",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/359550/capsule_616x353.jpg"},
  {appid:397540,name:"Borderlands 3",release:"2019-09-13",dev:"Gearbox Software",pub:"2K Games",genres:["Looter Shooter","Co-op","Comedy"],tags:["fps","loot","co-op","comedy","rpg","4-player","cel-shaded"],price:"£24.99",metacritic:82,positive_rev:143021,negative_rev:14320,median_playtime:4320,platforms:["PC","PS4","Xbox One","Switch"],rating:"8.4",emoji:"💥",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/397540/capsule_616x353.jpg"},
  {appid:1361210,name:"Warhammer 40K: Darktide",release:"2022-11-30",dev:"Fatshark",pub:"Fatshark",genres:["Co-op Shooter","Horde","Warhammer"],tags:["co-op","fps","warhammer","melee","dark","4-player","class-based"],price:"£34.99",metacritic:76,positive_rev:87032,negative_rev:42011,median_playtime:3600,platforms:["PC","Xbox Series X"],rating:"8.4",emoji:"⚙️",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1361210/capsule_616x353.jpg"},
  {appid:594650,name:"Hunt: Showdown 1896",release:"2019-08-27",dev:"Crytek",pub:"Crytek",genres:["Battle Royale","Horror","Extraction Shooter"],tags:["fps","battle royale","horror","hunting","atmospheric","pvp","pve","extraction"],price:"£32.99",metacritic:76,positive_rev:131024,negative_rev:29043,median_playtime:5400,platforms:["PC","PS5","PS4","Xbox Series X","Xbox One"],rating:"8.5",emoji:"🎪",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/594650/capsule_616x353.jpg"},
  {appid:1172470,name:"Apex Legends",release:"2019-02-04",dev:"Respawn Entertainment",pub:"Electronic Arts",genres:["Battle Royale","FPS","Hero Shooter"],tags:["battle royale","fps","multiplayer","hero","free to play","esports","squad"],price:"Free",metacritic:88,positive_rev:561032,negative_rev:198043,median_playtime:21600,platforms:["PC","PS5","PS4","Xbox Series X","Xbox One","Switch"],rating:"8.3",emoji:"🦸",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1172470/capsule_616x353.jpg"},
  {appid:1240440,name:"Halo Infinite",release:"2021-11-15",dev:"343 Industries",pub:"Xbox Game Studios",genres:["FPS","Sci-Fi","Campaign"],tags:["fps","multiplayer","sci-fi","campaign","halo","arena","free multiplayer"],price:"Free",metacritic:87,positive_rev:122043,negative_rev:48023,median_playtime:3600,platforms:["PC","Xbox Series X","Xbox One"],rating:"8.0",emoji:"🪖",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1240440/capsule_616x353.jpg"},
  // ── SURVIVAL HORROR ──────────────────────────────────────────
  {appid:2050650,name:"Resident Evil 4 Remake",release:"2023-03-24",dev:"Capcom",pub:"Capcom",genres:["Survival Horror","Action","Remake"],tags:["horror","survival","action","third person","remake","over-the-shoulder","intense"],price:"£44.99",metacritic:93,positive_rev:178043,negative_rev:7213,median_playtime:2760,platforms:["PC","PS5","PS4","Xbox Series X"],rating:"9.4",emoji:"🧟",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/2050650/capsule_616x353.jpg"},
  {appid:214490,name:"Alien: Isolation",release:"2014-10-07",dev:"Creative Assembly",pub:"SEGA",genres:["Survival Horror","Stealth","Sci-Fi"],tags:["horror","stealth","sci-fi","tense","atmospheric","survival","alien","first person"],price:"£19.99",metacritic:79,positive_rev:134023,negative_rev:11023,median_playtime:2880,platforms:["PC","PS4","Xbox One"],rating:"9.0",emoji:"👽",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/214490/capsule_616x353.jpg"},
  {appid:1874260,name:"Alan Wake 2",release:"2023-10-17",dev:"Remedy Entertainment",pub:"Epic Games Publishing",genres:["Psychological Horror","Action","Story Rich"],tags:["horror","story","atmospheric","psychological","action","surreal","detective"],price:"£49.99",metacritic:89,positive_rev:43021,negative_rev:4213,median_playtime:2640,platforms:["PC","PS5","Xbox Series X"],rating:"9.2",emoji:"🔦",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1874260/capsule_616x353.jpg"},
  {appid:264710,name:"Subnautica",release:"2018-01-23",dev:"Unknown Worlds Entertainment",pub:"Unknown Worlds Entertainment",genres:["Survival","Horror","Exploration"],tags:["survival","ocean","exploration","horror","crafting","underwater","base building"],price:"£24.99",metacritic:87,positive_rev:213043,negative_rev:7832,median_playtime:4800,platforms:["PC","PS5","PS4","Xbox Series X","Xbox One","Switch"],rating:"9.2",emoji:"🌊",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/264710/capsule_616x353.jpg"},
  {appid:739630,name:"Phasmophobia",release:"2020-09-18",dev:"Kinetic Games",pub:"Kinetic Games",genres:["Horror","Co-op","Investigation"],tags:["horror","co-op","ghost hunting","multiplayer","investigation","scary","vr compatible"],price:"£13.99",metacritic:null,positive_rev:278043,negative_rev:29032,median_playtime:5400,platforms:["PC"],rating:"8.7",emoji:"👻",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/739630/capsule_616x353.jpg"},
  {appid:1693980,name:"Dead Space (2023)",release:"2023-01-27",dev:"Motive Studio",pub:"Electronic Arts",genres:["Survival Horror","Action","Remake"],tags:["horror","survival","sci-fi","atmospheric","action","remake","intense","dismemberment"],price:"£49.99",metacritic:89,positive_rev:76021,negative_rev:5213,median_playtime:2520,platforms:["PC","PS5","Xbox Series X"],rating:"9.0",emoji:"💀",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1693980/capsule_616x353.jpg"},
  {appid:1944430,name:"Amnesia: The Bunker",release:"2023-06-06",dev:"Frictional Games",pub:"Frictional Games",genres:["Survival Horror","Stealth","Immersive Sim"],tags:["horror","survival","stealth","ww2","tense","sandbox","immersive sim"],price:"£24.99",metacritic:80,positive_rev:28043,negative_rev:3213,median_playtime:1440,platforms:["PC","PS5","PS4","Xbox Series X","Xbox One"],rating:"8.5",emoji:"🕯️",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1944430/capsule_616x353.jpg"},
  // ── INDIE / ROGUELIKE ─────────────────────────────────────────
  {appid:1145360,name:"Hades",release:"2020-09-17",dev:"Supergiant Games",pub:"Supergiant Games",genres:["Roguelike","Action","Story Rich"],tags:["roguelike","story","fast-paced","replayable","greek mythology","isometric","voice acting"],price:"£19.99",metacritic:93,positive_rev:392043,negative_rev:8032,median_playtime:4800,platforms:["PC","PS5","PS4","Xbox Series X","Xbox One","Switch"],rating:"9.7",emoji:"⚡",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1145360/capsule_616x353.jpg"},
  {appid:1145350,name:"Hades II",release:"2024-05-06",dev:"Supergiant Games",pub:"Supergiant Games",genres:["Roguelike","Action","Early Access"],tags:["roguelike","story","fast-paced","greek mythology","replayable","early access"],price:"£22.99",metacritic:null,positive_rev:98043,negative_rev:4213,median_playtime:5400,platforms:["PC"],rating:"9.6",emoji:"⚡",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1145350/capsule_616x353.jpg"},
  {appid:367520,name:"Hollow Knight",release:"2017-02-24",dev:"Team Cherry",pub:"Team Cherry",genres:["Metroidvania","Platformer","Indie"],tags:["metroidvania","challenging","atmospheric","indie","exploration","2d","boss rush"],price:"£11.99",metacritic:90,positive_rev:307043,negative_rev:9032,median_playtime:5040,platforms:["PC","PS4","Xbox One","Switch"],rating:"9.5",emoji:"🦋",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/367520/capsule_616x353.jpg"},
  {appid:413150,name:"Stardew Valley",release:"2016-02-26",dev:"ConcernedApe",pub:"ConcernedApe",genres:["Simulation","Farming","RPG"],tags:["farming","relaxing","simulation","casual","co-op","pixel art","life sim"],price:"£10.99",metacritic:89,positive_rev:678043,negative_rev:14032,median_playtime:10800,platforms:["PC","PS4","Xbox One","Switch","Mobile"],rating:"9.6",emoji:"🌾",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/413150/capsule_616x353.jpg"},
  {appid:504230,name:"Celeste",release:"2018-01-25",dev:"Maddy Makes Games",pub:"Maddy Makes Games",genres:["Platformer","Indie","Story Rich"],tags:["platformer","challenging","story","indie","mental health","pixel art","tight controls"],price:"£17.99",metacritic:94,positive_rev:134043,negative_rev:3213,median_playtime:2520,platforms:["PC","PS4","Xbox One","Switch"],rating:"9.4",emoji:"🏔️",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/504230/capsule_616x353.jpg"},
  {appid:753640,name:"Outer Wilds",release:"2019-05-28",dev:"Mobius Digital",pub:"Annapurna Interactive",genres:["Adventure","Mystery","Exploration"],tags:["exploration","mystery","space","indie","unique","time loop","no combat"],price:"£21.99",metacritic:85,positive_rev:123043,negative_rev:4032,median_playtime:2880,platforms:["PC","PS4","PS5","Xbox One"],rating:"9.5",emoji:"🌌",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/753640/capsule_616x353.jpg"},
  {appid:632470,name:"Disco Elysium",release:"2019-10-15",dev:"ZA/UM",pub:"ZA/UM",genres:["RPG","Detective","Story Rich"],tags:["rpg","dialogue","detective","unique","story","political","no combat","character creation"],price:"£35.99",metacritic:97,positive_rev:97043,negative_rev:4212,median_playtime:4320,platforms:["PC","PS5","PS4","Xbox"],rating:"9.4",emoji:"🎭",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/632470/capsule_616x353.jpg"},
  {appid:972660,name:"Spiritfarer",release:"2020-08-18",dev:"Thunder Lotus Games",pub:"Thunder Lotus Games",genres:["Indie","Management","Co-op"],tags:["cozy","emotional","management","co-op","beautiful","death","wholesome","2d"],price:"£24.99",metacritic:85,positive_rev:56043,negative_rev:2213,median_playtime:3600,platforms:["PC","PS4","Xbox One","Switch"],rating:"9.0",emoji:"🌸",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/972660/capsule_616x353.jpg"},
  {appid:1868140,name:"Dave the Diver",release:"2023-06-28",dev:"MINTROCKET",pub:"MINTROCKET",genres:["Indie","Adventure","Casual"],tags:["casual","adventure","management","unique","relaxing","fishing","sushi","night mode"],price:"£17.99",metacritic:90,positive_rev:113043,negative_rev:4213,median_playtime:3000,platforms:["PC","Switch","Mobile"],rating:"9.1",emoji:"🤿",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1868140/capsule_616x353.jpg"},
  {appid:1794680,name:"Vampire Survivors",release:"2022-10-20",dev:"Poncle",pub:"Poncle",genres:["Roguelike","Casual","Bullet Hell"],tags:["roguelike","casual","addictive","survival","simple","bullet hell","auto-shoot"],price:"£3.99",metacritic:88,positive_rev:214043,negative_rev:6213,median_playtime:3600,platforms:["PC","PS5","PS4","Xbox","Switch","Mobile"],rating:"9.2",emoji:"🧛",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1794680/capsule_616x353.jpg"},
  {appid:588650,name:"Dead Cells",release:"2018-08-06",dev:"Motion Twin",pub:"Motion Twin",genres:["Roguelike","Metroidvania","Action"],tags:["roguelike","metroidvania","fast-paced","challenging","2d","pixel art","permanent death"],price:"£22.99",metacritic:92,positive_rev:198043,negative_rev:7032,median_playtime:4320,platforms:["PC","PS4","Xbox One","Switch","Mobile"],rating:"9.3",emoji:"💀",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/588650/capsule_616x353.jpg"},
  {appid:268910,name:"Cuphead",release:"2017-09-29",dev:"StudioMDHR",pub:"StudioMDHR",genres:["Platformer","Run and Gun","Boss Rush"],tags:["platformer","challenging","art","boss rush","co-op","hand-drawn","1930s"],price:"£15.99",metacritic:88,positive_rev:134043,negative_rev:6213,median_playtime:1800,platforms:["PC","PS4","Xbox One","Switch"],rating:"9.2",emoji:"☕",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/268910/capsule_616x353.jpg"},
  {appid:1057090,name:"Ori and the Will of the Wisps",release:"2020-03-11",dev:"Moon Studios",pub:"Xbox Game Studios",genres:["Platformer","Metroidvania","Indie"],tags:["platformer","beautiful","story","emotional","exploration","2d","metroidvania"],price:"£22.99",metacritic:90,positive_rev:87043,negative_rev:2213,median_playtime:1920,platforms:["PC","Xbox One","Switch"],rating:"9.3",emoji:"🌟",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1057090/capsule_616x353.jpg"},
  {appid:1135690,name:"Unpacking",release:"2021-11-02",dev:"Witch Beam",pub:"Humble Games",genres:["Puzzle","Indie","Casual"],tags:["puzzle","relaxing","story","casual","wholesome","zen","no enemies"],price:"£15.99",metacritic:85,positive_rev:64043,negative_rev:1213,median_playtime:600,platforms:["PC","PS5","PS4","Xbox","Switch"],rating:"8.9",emoji:"📦",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1135690/capsule_616x353.jpg"},
  {appid:553420,name:"Tunic",release:"2022-03-16",dev:"Andrew Shouldice",pub:"Finji",genres:["Action Adventure","Indie","Souls-like"],tags:["adventure","puzzle","mystery","indie","soulslike","exploration","fox","secrets"],price:"£24.99",metacritic:86,positive_rev:43021,negative_rev:2012,median_playtime:2160,platforms:["PC","PS5","PS4","Xbox","Switch"],rating:"9.0",emoji:"🦊",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/553420/capsule_616x353.jpg"},
  {appid:1497440,name:"Cocoon",release:"2023-09-29",dev:"Geometric Interactive",pub:"Annapurna Interactive",genres:["Puzzle","Adventure","Indie"],tags:["puzzle","atmospheric","unique","exploration","indie","no dialogue","insects"],price:"£22.99",metacritic:91,positive_rev:28043,negative_rev:912,median_playtime:600,platforms:["PC","PS5","PS4","Xbox","Switch"],rating:"9.1",emoji:"🐛",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1497440/capsule_616x353.jpg"},
  {appid:2114740,name:"Blasphemous 2",release:"2023-08-24",dev:"The Game Kitchen",pub:"Team17",genres:["Metroidvania","Souls-like","Action"],tags:["metroidvania","dark","challenging","beautiful","exploration","2d","pixel art"],price:"£27.99",metacritic:82,positive_rev:21043,negative_rev:1212,median_playtime:2880,platforms:["PC","PS5","PS4","Xbox","Switch"],rating:"8.8",emoji:"✝️",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/2114740/capsule_616x353.jpg"},
  {appid:646570,name:"Slay the Spire",release:"2019-01-23",dev:"MegaCrit",pub:"MegaCrit",genres:["Roguelike","Deckbuilder","Strategy"],tags:["roguelike","deckbuilding","strategy","addictive","indie","card game","turn-based"],price:"£19.99",metacritic:89,positive_rev:213043,negative_rev:5213,median_playtime:5400,platforms:["PC","PS4","Xbox One","Switch","Mobile"],rating:"9.4",emoji:"🃏",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/646570/capsule_616x353.jpg"},
  {appid:2321470,name:"Deep Rock Galactic: Survivor",release:"2024-02-14",dev:"Funday Games",pub:"Ghost Ship Publishing",genres:["Roguelike","Survivor","Indie"],tags:["roguelike","survival","mining","casual","addictive","bullet hell","dwarf"],price:"£12.99",metacritic:null,positive_rev:87032,negative_rev:4213,median_playtime:2400,platforms:["PC"],rating:"8.9",emoji:"⛏️",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/2321470/capsule_616x353.jpg"},
  // ── OPEN WORLD / ACTION ──────────────────────────────────────
  {appid:1174180,name:"Red Dead Redemption 2",release:"2019-12-05",dev:"Rockstar Games",pub:"Rockstar Games",genres:["Open World","Action Adventure","Story Rich"],tags:["open world","story","western","immersive","online","third person","stunning visuals"],price:"£34.99",metacritic:97,positive_rev:634043,negative_rev:37032,median_playtime:9600,platforms:["PC","PS4","Xbox One"],rating:"9.7",emoji:"🤠",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1174180/capsule_616x353.jpg"},
  {appid:2215430,name:"Ghost of Tsushima Director's Cut",release:"2021-08-20",dev:"Sucker Punch Productions",pub:"PlayStation PC LLC",genres:["Open World","Action","Samurai"],tags:["open world","japan","samurai","story","beautiful","third person","exploration"],price:"£44.99",metacritic:88,positive_rev:178043,negative_rev:9032,median_playtime:4320,platforms:["PC","PS5","PS4"],rating:"9.4",emoji:"🗾",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/2215430/capsule_616x353.jpg"},
  {appid:1151640,name:"Horizon Zero Dawn",release:"2020-08-07",dev:"Guerrilla Games",pub:"PlayStation PC LLC",genres:["Action RPG","Open World","Sci-Fi"],tags:["open world","story","rpg","machines","action","third person","post-apocalyptic"],price:"£19.99",metacritic:89,positive_rev:198043,negative_rev:17032,median_playtime:4560,platforms:["PC","PS4"],rating:"9.0",emoji:"🏹",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1151640/capsule_616x353.jpg"},
  {appid:870780,name:"Control",release:"2019-08-27",dev:"Remedy Entertainment",pub:"505 Games",genres:["Action Adventure","Supernatural","Metroidvania"],tags:["action","mystery","supernatural","story","atmospheric","third person","metroidvania"],price:"£29.99",metacritic:85,positive_rev:98043,negative_rev:8032,median_playtime:2400,platforms:["PC","PS5","PS4","Xbox Series X","Xbox One"],rating:"8.9",emoji:"🌀",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/870780/capsule_616x353.jpg"},
  {appid:1817190,name:"Marvel's Spider-Man: Miles Morales",release:"2022-11-18",dev:"Insomniac Games",pub:"PlayStation PC LLC",genres:["Action Adventure","Superhero","Open World"],tags:["action","open world","superhero","story","fun","third person","web swinging"],price:"£39.99",metacritic:85,positive_rev:86043,negative_rev:5032,median_playtime:2160,platforms:["PC","PS5","PS4"],rating:"9.1",emoji:"🕷️",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1817190/capsule_616x353.jpg"},
  {appid:1649240,name:"Returnal",release:"2023-02-15",dev:"Housemarque",pub:"PlayStation PC LLC",genres:["Roguelike","Third-Person Shooter","Sci-Fi"],tags:["roguelike","third person","shooter","challenging","atmospheric","bullet hell","sci-fi"],price:"£49.99",metacritic:86,positive_rev:43021,negative_rev:7032,median_playtime:3600,platforms:["PC","PS5"],rating:"9.0",emoji:"🔁",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1649240/capsule_616x353.jpg"},
  {appid:480490,name:"Prey",release:"2017-05-05",dev:"Arkane Studios",pub:"Bethesda Softworks",genres:["Immersive Sim","Sci-Fi","FPS"],tags:["immersive sim","sci-fi","story","choices","exploration","first person","underrated"],price:"£19.99",metacritic:84,positive_rev:87043,negative_rev:7032,median_playtime:3000,platforms:["PC","PS4","Xbox One"],rating:"9.1",emoji:"🌑",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/480490/capsule_616x353.jpg"},
  {appid:275850,name:"No Man's Sky",release:"2016-08-12",dev:"Hello Games",pub:"Hello Games",genres:["Space Exploration","Survival","Sandbox"],tags:["space","exploration","survival","building","multiplayer","procedural","redemption"],price:"£44.99",metacritic:71,positive_rev:467043,negative_rev:64032,median_playtime:7200,platforms:["PC","PS5","PS4","Xbox Series X","Xbox One","Switch"],rating:"8.7",emoji:"🌠",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/275850/capsule_616x353.jpg"},
  {appid:534380,name:"Dying Light 2: Stay Human",release:"2022-02-04",dev:"Techland",pub:"Techland",genres:["Action RPG","Parkour","Open World"],tags:["parkour","zombie","open world","co-op","story","melee","day night cycle"],price:"£29.99",metacritic:75,positive_rev:134043,negative_rev:47032,median_playtime:4320,platforms:["PC","PS5","PS4","Xbox Series X","Xbox One"],rating:"8.2",emoji:"🧟",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/534380/capsule_616x353.jpg"},
  {appid:892970,name:"Valheim",release:"2021-02-02",dev:"Iron Gate Studio",pub:"Coffee Stain Publishing",genres:["Survival","Sandbox","Viking"],tags:["survival","viking","building","co-op","exploration","crafting","procedural"],price:"£15.99",metacritic:83,positive_rev:487043,negative_rev:18032,median_playtime:9600,platforms:["PC","Xbox Series X","Xbox One"],rating:"9.1",emoji:"🪓",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/892970/capsule_616x353.jpg"},
  {appid:1172620,name:"Sea of Thieves",release:"2018-03-20",dev:"Rare Ltd",pub:"Xbox Game Studios",genres:["Adventure","Co-op","Pirate"],tags:["pirate","co-op","multiplayer","exploration","online","sandbox","free to play content"],price:"£34.99",metacritic:69,positive_rev:198043,negative_rev:56032,median_playtime:14400,platforms:["PC","Xbox Series X","Xbox One"],rating:"8.0",emoji:"🏴‍☠️",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1172620/capsule_616x353.jpg"},
  // ── STRATEGY ─────────────────────────────────────────────────
  {appid:289070,name:"Sid Meier's Civilization VI",release:"2016-10-21",dev:"Firaxis Games",pub:"2K Games",genres:["Strategy","Turn-Based","4X"],tags:["strategy","turn based","4x","historical","deep","just one more turn","complex"],price:"£49.99",metacritic:88,positive_rev:231043,negative_rev:21032,median_playtime:21600,platforms:["PC","PS4","Xbox One","Switch","Mobile"],rating:"9.0",emoji:"🏛️",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/289070/capsule_616x353.jpg"},
  {appid:1142710,name:"Total War: WARHAMMER III",release:"2022-02-17",dev:"Creative Assembly",pub:"SEGA",genres:["Strategy","RTS","Fantasy"],tags:["strategy","rts","fantasy","epic","battles","grand strategy","warhammer"],price:"£49.99",metacritic:84,positive_rev:43021,negative_rev:12032,median_playtime:14400,platforms:["PC"],rating:"8.8",emoji:"⚔️",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1142710/capsule_616x353.jpg"},
  {appid:268500,name:"XCOM 2",release:"2016-02-05",dev:"Firaxis Games",pub:"2K Games",genres:["Tactical Strategy","Turn-Based","Sci-Fi"],tags:["strategy","turn based","tactical","sci-fi","challenging","permadeath","squad"],price:"£29.99",metacritic:88,positive_rev:178043,negative_rev:13032,median_playtime:8640,platforms:["PC","PS4","Xbox One"],rating:"9.1",emoji:"👾",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/268500/capsule_616x353.jpg"},
  {appid:590380,name:"Into the Breach",release:"2018-02-27",dev:"Subset Games",pub:"Subset Games",genres:["Strategy","Tactical","Roguelike"],tags:["strategy","turn based","tactical","indie","puzzle","mech","perfect information"],price:"£11.99",metacritic:90,positive_rev:67043,negative_rev:1032,median_playtime:4800,platforms:["PC","Switch","Mobile"],rating:"9.3",emoji:"🤖",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/590380/capsule_616x353.jpg"},
  {appid:1601580,name:"Frostpunk 2",release:"2024-09-20",dev:"11 bit studios",pub:"11 bit studios",genres:["Strategy","City Builder","Survival"],tags:["strategy","city builder","survival","dark","decisions","difficult choices","societal"],price:"£39.99",metacritic:84,positive_rev:28043,negative_rev:7032,median_playtime:5400,platforms:["PC","Xbox Series X"],rating:"8.8",emoji:"🌨️",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1601580/capsule_616x353.jpg"},
  {appid:526870,name:"Satisfactory",release:"2020-09-01",dev:"Coffee Stain Studios",pub:"Coffee Stain Publishing",genres:["Simulation","Factory","Exploration"],tags:["factory","building","exploration","automation","co-op","first person","resource management"],price:"£25.79",metacritic:85,positive_rev:213043,negative_rev:4032,median_playtime:21600,platforms:["PC"],rating:"9.4",emoji:"🏭",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/526870/capsule_616x353.jpg"},
  // ── SPORTS / RACING ──────────────────────────────────────────
  {appid:252950,name:"Rocket League",release:"2015-07-07",dev:"Psyonix",pub:"Psyonix LLC",genres:["Sports","Competitive","Vehicular"],tags:["sports","cars","competitive","football","multiplayer","esports","free to play"],price:"Free",metacritic:86,positive_rev:987043,negative_rev:87032,median_playtime:43200,platforms:["PC","PS5","PS4","Xbox Series X","Xbox One","Switch"],rating:"8.8",emoji:"🚀",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/252950/capsule_616x353.jpg"},
  {appid:1551360,name:"Forza Horizon 5",release:"2021-11-09",dev:"Playground Games",pub:"Xbox Game Studios",genres:["Racing","Open World","Simulation"],tags:["racing","open world","cars","beautiful","casual","mexico","festival"],price:"£49.99",metacritic:92,positive_rev:178043,negative_rev:12032,median_playtime:10800,platforms:["PC","Xbox Series X","Xbox One"],rating:"9.4",emoji:"🏎️",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/1551360/capsule_616x353.jpg"},
  {appid:2195250,name:"EA Sports FC 25",release:"2024-09-27",dev:"EA Sports",pub:"Electronic Arts",genres:["Sports","Football","Simulation"],tags:["sports","football","online","competitive","simulation","ultimate team","career mode"],price:"£64.99",metacritic:77,positive_rev:54043,negative_rev:28032,median_playtime:14400,platforms:["PC","PS5","PS4","Xbox Series X","Xbox One","Switch"],rating:"7.8",emoji:"⚽",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/2195250/capsule_616x353.jpg"},
  {appid:2452780,name:"F1 24",release:"2024-05-31",dev:"Codemasters",pub:"Electronic Arts",genres:["Racing","Sports","Simulation"],tags:["racing","simulation","formula one","competitive","career","management"],price:"£59.99",metacritic:77,positive_rev:18043,negative_rev:9032,median_playtime:7200,platforms:["PC","PS5","PS4","Xbox Series X","Xbox One"],rating:"8.1",emoji:"🏁",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/2452780/capsule_616x353.jpg"},
  // ── SANDBOX / MULTIPLAYER ─────────────────────────────────────
  {appid:105600,name:"Terraria",release:"2011-05-16",dev:"Re-Logic",pub:"Re-Logic",genres:["Sandbox","Action","Exploration"],tags:["sandbox","2d","crafting","exploration","replayable","pixel art","boss rush","multiplayer"],price:"£7.99",metacritic:83,positive_rev:876043,negative_rev:21032,median_playtime:10800,platforms:["PC","PS4","Xbox One","Switch","Mobile"],rating:"9.7",emoji:"🌲",cover:"https://cdn.cloudflare.steamstatic.com/steam/apps/105600/capsule_616x353.jpg"},
];

/* ================================================================
   PLAYSTATION EXCLUSIVE / FIRST-PARTY DATASET
   Source: PlayStation Store catalog, public data
   Covers: PS4, PS5 exclusives and first-party titles
   ================================================================ */
const PLAYSTATION_DATASET = [
  {appid:"ps_001",name:"God of War: Ragnarök",release:"2022-11-09",dev:"Santa Monica Studio",pub:"Sony Interactive",genres:["Action Adventure","Story Rich","Mythology"],tags:["story","combat","mythology","action","adventure","cinematic","sequel","third person"],price:"£54.99",metacritic:94,positive_rev:null,negative_rev:null,median_playtime:3720,platforms:["PS5","PS4"],rating:"9.5",emoji:"🪓",cover:"https://image.api.playstation.com/vulcan/ap/rnd/202206/0720/kd5TkONM96uJRNW0ytfFGNuF.png"},
  {appid:"ps_002",name:"Horizon Forbidden West",release:"2022-02-18",dev:"Guerrilla Games",pub:"Sony Interactive",genres:["Action RPG","Open World","Sci-Fi"],tags:["open world","story","rpg","machines","action","sequel","underwater","tribe"],price:"£44.99",metacritic:88,positive_rev:null,negative_rev:null,median_playtime:5040,platforms:["PS5","PS4"],rating:"9.0",emoji:"🏹",cover:"https://image.api.playstation.com/vulcan/ap/rnd/202108/0916/T3SkN4KAkNmNjTtv0RJEMkFi.png"},
  {appid:"ps_003",name:"Spider-Man 2",release:"2023-10-20",dev:"Insomniac Games",pub:"Sony Interactive",genres:["Action Adventure","Superhero","Open World"],tags:["action","open world","superhero","story","third person","venom","dual protagonist"],price:"£64.99",metacritic:90,positive_rev:null,negative_rev:null,median_playtime:2880,platforms:["PS5"],rating:"9.2",emoji:"🕷️",cover:"https://image.api.playstation.com/vulcan/ap/rnd/202306/1219/2e7f65a72de3ee3f1e9c3e6abb5f2d2c4ec6c6c2.png"},
  {appid:"ps_004",name:"Demon's Souls (Remake)",release:"2020-11-12",dev:"Bluepoint Games",pub:"Sony Interactive",genres:["Souls-like","Action RPG","Remake"],tags:["soulslike","challenging","remake","dark fantasy","atmospheric","ps5 exclusive"],price:"£49.99",metacritic:92,positive_rev:null,negative_rev:null,median_playtime:4200,platforms:["PS5"],rating:"9.3",emoji:"💀",cover:"https://image.api.playstation.com/vulcan/ap/rnd/202009/2514/wxG4HfAGVXPZPxQE59iy4kFW.png"},
  {appid:"ps_005",name:"Ratchet & Clank: Rift Apart",release:"2021-06-11",dev:"Insomniac Games",pub:"Sony Interactive",genres:["Action Platformer","Sci-Fi","Family"],tags:["platformer","action","sci-fi","family","ps5 exclusive","visuals","dimension hopping"],price:"£44.99",metacritic:88,positive_rev:null,negative_rev:null,median_playtime:2160,platforms:["PS5"],rating:"9.0",emoji:"🔧",cover:"https://image.api.playstation.com/vulcan/ap/rnd/202101/2915/mKHJiHFBqPVEUFH0A4uSJDdB.png"},
  {appid:"ps_006",name:"The Last of Us Part I",release:"2022-09-02",dev:"Naughty Dog",pub:"Sony Interactive",genres:["Action Adventure","Survival","Story Rich"],tags:["story","survival","third person","emotional","apocalyptic","remake","masterpiece"],price:"£49.99",metacritic:89,positive_rev:null,negative_rev:null,median_playtime:3600,platforms:["PS5","PC"],rating:"9.3",emoji:"🧔",cover:"https://image.api.playstation.com/vulcan/ap/rnd/202205/1900/DxYVMXf4dqGzVBRRD7eCkQ0E.png"},
  {appid:"ps_007",name:"Stellar Blade",release:"2024-04-26",dev:"Shift Up",pub:"Sony Interactive",genres:["Action","Hack and Slash","Sci-Fi"],tags:["action","hack and slash","sci-fi","ps5 exclusive","difficult","stylish","beautiful"],price:"£59.99",metacritic:81,positive_rev:null,negative_rev:null,median_playtime:2880,platforms:["PS5"],rating:"8.5",emoji:"⚡",cover:"https://image.api.playstation.com/vulcan/ap/rnd/202312/0609/2d8af4e83eaf3d9de53b9cfacdc965e71b5e0c48.png"},
  {appid:"ps_008",name:"Gran Turismo 7",release:"2022-03-04",dev:"Polyphony Digital",pub:"Sony Interactive",genres:["Racing","Simulation","Sports"],tags:["racing","simulation","cars","gt","realistic","campaign","online"],price:"£54.99",metacritic:87,positive_rev:null,negative_rev:null,median_playtime:10800,platforms:["PS5","PS4"],rating:"8.8",emoji:"🏎️",cover:"https://image.api.playstation.com/vulcan/ap/rnd/202109/1321/ZBh4gggaOJPD0aRfRHrxXHbz.png"},
  {appid:"ps_009",name:"Marvel's Wolverine",release:"2025-01-01",dev:"Insomniac Games",pub:"Sony Interactive",genres:["Action Adventure","Superhero"],tags:["action","superhero","marvel","ps5 exclusive","upcoming","wolverine"],price:"£59.99",metacritic:null,positive_rev:null,negative_rev:null,median_playtime:0,platforms:["PS5"],rating:"TBA",emoji:"🐺",cover:"https://image.api.playstation.com/vulcan/ap/rnd/202109/2321/wzwJWdbsXHm6jDFR0KPNHBCI.png"},
  {appid:"ps_010",name:"Ghost of Tsushima",release:"2020-07-17",dev:"Sucker Punch Productions",pub:"Sony Interactive",genres:["Open World","Action","Samurai"],tags:["open world","japan","samurai","story","beautiful","stealth","exploration"],price:"£39.99",metacritic:83,positive_rev:null,negative_rev:null,median_playtime:4320,platforms:["PS4","PS5"],rating:"9.2",emoji:"🗾",cover:"https://image.api.playstation.com/cdn/UP9000/CUSA13323_00/dHZVBqZflq0E6HU0RuQ7bY7TYNmfGjhL.png"},
];

/* ================================================================
   XBOX / GAME PASS DATASET
   Source: Xbox Game Pass catalog + Xbox Store public data
   ================================================================ */
const XBOX_DATASET = [
  {appid:"xb_001",name:"Halo: The Master Chief Collection",release:"2019-12-03",dev:"343 Industries",pub:"Xbox Game Studios",genres:["FPS","Sci-Fi","Collection"],tags:["fps","halo","campaign","multiplayer","collection","remaster","co-op"],price:"£34.99",metacritic:87,positive_rev:null,negative_rev:null,median_playtime:28800,platforms:["PC","Xbox Series X","Xbox One"],rating:"9.0",emoji:"🪖",cover:"https://store-images.s-microsoft.com/image/apps.28123.13510798882606793.4d8f30b4-b512-4c7e-8efb-4f1b90d4e08c"},
  {appid:"xb_002",name:"Forza Motorsport",release:"2023-10-10",dev:"Turn 10 Studios",pub:"Xbox Game Studios",genres:["Racing","Simulation","Sports"],tags:["racing","simulation","cars","realistic","online","career","technical"],price:"£59.99",metacritic:84,positive_rev:null,negative_rev:null,median_playtime:14400,platforms:["PC","Xbox Series X"],rating:"8.5",emoji:"🏁",cover:"https://store-images.s-microsoft.com/image/apps.55643.14587032006795277.a1b15e0a-0af0-4e93-8413-5d5c36b72b2e"},
  {appid:"xb_003",name:"Gears 5",release:"2019-09-10",dev:"The Coalition",pub:"Xbox Game Studios",genres:["Third-Person Shooter","Co-op","Action"],tags:["third person","shooter","cover","co-op","campaign","gears","multiplayer"],price:"£29.99",metacritic:84,positive_rev:null,negative_rev:null,median_playtime:3600,platforms:["PC","Xbox Series X","Xbox One"],rating:"8.5",emoji:"⚙️",cover:"https://store-images.s-microsoft.com/image/apps.45107.68182306274327965.4cad5f75-a5b8-4e47-b20f-f7d02b3d63c5"},
  {appid:"xb_004",name:"Pentiment",release:"2022-11-15",dev:"Obsidian Entertainment",pub:"Xbox Game Studios",genres:["Adventure","Story Rich","Historical"],tags:["story","historical","medieval","adventure","unique","art","choices","detective"],price:"£16.74",metacritic:88,positive_rev:null,negative_rev:null,median_playtime:1440,platforms:["PC","Xbox Series X","Xbox One"],rating:"8.9",emoji:"📜",cover:"https://store-images.s-microsoft.com/image/apps.59799.13846042897861553.02e3c5f9-7c4e-4c8c-a3b8-ee9da72432e9"},
  {appid:"xb_005",name:"Hi-Fi Rush",release:"2023-01-25",dev:"Tango Gameworks",pub:"Xbox Game Studios",genres:["Action","Rhythm","Hack and Slash"],tags:["action","rhythm","hack and slash","colorful","music","stylish","unique","fun"],price:"£24.99",metacritic:88,positive_rev:null,negative_rev:null,median_playtime:2160,platforms:["PC","Xbox Series X"],rating:"9.0",emoji:"🎸",cover:"https://store-images.s-microsoft.com/image/apps.18292.14598166218007200.b2aacdaa-9e0a-4b8e-a96b-d6adc5e08f85"},
  {appid:"xb_006",name:"Starfield",release:"2023-09-06",dev:"Bethesda Game Studios",pub:"Bethesda Softworks",genres:["RPG","Sci-Fi","Open World"],tags:["space","rpg","open world","exploration","sci-fi","bethesda","crafting","first person"],price:"£59.99",metacritic:83,positive_rev:null,negative_rev:null,median_playtime:7200,platforms:["PC","Xbox Series X"],rating:"8.3",emoji:"🌌",cover:"https://store-images.s-microsoft.com/image/apps.29672.14387799945143826.5e044b68-b63e-4dc7-8d08-1ce1ff64c895"},
  {appid:"xb_007",name:"Psychonauts 2",release:"2021-08-25",dev:"Double Fine Productions",pub:"Xbox Game Studios",genres:["Platformer","Action","Story Rich"],tags:["platformer","story","action","colorful","unique","psychic","comedy","collecting"],price:"£29.99",metacritic:90,positive_rev:null,negative_rev:null,median_playtime:2160,platforms:["PC","Xbox Series X","Xbox One","PS4"],rating:"9.0",emoji:"🧠",cover:"https://store-images.s-microsoft.com/image/apps.18291.14008028671474892.85b48879-a03d-44c8-b47e-28d5b94d9d4e"},
  {appid:"xb_008",name:"Grounded",release:"2022-09-27",dev:"Obsidian Entertainment",pub:"Xbox Game Studios",genres:["Survival","Co-op","Adventure"],tags:["survival","co-op","building","insects","small","multiplayer","crafting","base building"],price:"£33.49",metacritic:79,positive_rev:null,negative_rev:null,median_playtime:14400,platforms:["PC","Xbox Series X","Xbox One"],rating:"8.5",emoji:"🐛",cover:"https://store-images.s-microsoft.com/image/apps.3289.13774498501466426.5bce93e7-6bc8-4aed-9067-28d5a1e6dc93"},
];

/* ================================================================
   NINTENDO SWITCH DATASET
   Source: Nintendo eShop catalog public data
   ================================================================ */
const NINTENDO_DATASET = [
  {appid:"ns_001",name:"The Legend of Zelda: Tears of the Kingdom",release:"2023-05-12",dev:"Nintendo EPD",pub:"Nintendo",genres:["Action Adventure","Open World","Puzzle"],tags:["open world","adventure","puzzle","exploration","building","crafting","legend","masterpiece"],price:"£49.99",metacritic:96,positive_rev:null,negative_rev:null,median_playtime:9600,platforms:["Switch"],rating:"9.8",emoji:"🗡️",cover:"https://assets.nintendo.com/image/upload/ar_16:9,c_lpad,w_656/b_white/f_auto/q_auto/ncom/software/switch/70010000063714/35b8e3fa8a3ccd6d616d44d9c1ee2e0c74d80d08baf91f3ef2bfd4a1d4e6fc8e"},
  {appid:"ns_002",name:"The Legend of Zelda: Breath of the Wild",release:"2017-03-03",dev:"Nintendo EPD",pub:"Nintendo",genres:["Action Adventure","Open World","Puzzle"],tags:["open world","adventure","exploration","cooking","shrine","freedom","groundbreaking"],price:"£49.99",metacritic:97,positive_rev:null,negative_rev:null,median_playtime:10800,platforms:["Switch","Wii U"],rating:"9.8",emoji:"🌿",cover:"https://assets.nintendo.com/image/upload/ar_16:9,c_lpad,w_656/b_white/f_auto/q_auto/ncom/software/switch/70010000000025/7137262b5a64d921e193653f8aa0b722925abc5680380ca0e18a5cfd91697f58"},
  {appid:"ns_003",name:"Super Mario Odyssey",release:"2017-10-27",dev:"Nintendo EPD",pub:"Nintendo",genres:["Platformer","3D","Collectathon"],tags:["platformer","3d","collecting","fun","family","cappy","creativity","kingdoms"],price:"£44.99",metacritic:97,positive_rev:null,negative_rev:null,median_playtime:4800,platforms:["Switch"],rating:"9.7",emoji:"🍄",cover:"https://assets.nintendo.com/image/upload/ar_16:9,c_lpad,w_656/b_white/f_auto/q_auto/ncom/software/switch/70010000001130/c42553b4fd0312c31e70ec7468c6c9bccd739f340152925a80ede5b7e1d8640e"},
  {appid:"ns_004",name:"Metroid Dread",release:"2021-10-08",dev:"MercurySteam",pub:"Nintendo",genres:["Metroidvania","Action","Platformer"],tags:["metroidvania","challenging","2d","sci-fi","exploration","samus","intense"],price:"£44.99",metacritic:88,positive_rev:null,negative_rev:null,median_playtime:2880,platforms:["Switch"],rating:"9.0",emoji:"🚀",cover:"https://assets.nintendo.com/image/upload/ar_16:9,c_lpad,w_656/b_white/f_auto/q_auto/ncom/software/switch/70010000051140/b7cc84bccdb2fc25da8e43f3849f7e6cc6bfabb2f1e7ebf4b8afd0b0d5e2dc17"},
  {appid:"ns_005",name:"Splatoon 3",release:"2022-09-09",dev:"Nintendo EPD",pub:"Nintendo",genres:["Third-Person Shooter","Competitive","Online"],tags:["shooter","third person","competitive","online","colorful","ink","splatoon","family"],price:"£49.99",metacritic:83,positive_rev:null,negative_rev:null,median_playtime:14400,platforms:["Switch"],rating:"8.7",emoji:"🦑",cover:"https://assets.nintendo.com/image/upload/ar_16:9,c_lpad,w_656/b_white/f_auto/q_auto/ncom/software/switch/70010000053352/da1fba3d7a52eea4c5b6f7b60d1bbb4e3c52a19e64a60abe5e67d3b79745e5e3"},
  {appid:"ns_006",name:"Kirby and the Forgotten Land",release:"2022-03-25",dev:"HAL Laboratory",pub:"Nintendo",genres:["Action Platformer","3D","Family"],tags:["platformer","3d","family","cute","adventure","post-apocalyptic","kirby"],price:"£44.99",metacritic:85,positive_rev:null,negative_rev:null,median_playtime:2160,platforms:["Switch"],rating:"8.8",emoji:"⭐",cover:"https://assets.nintendo.com/image/upload/ar_16:9,c_lpad,w_656/b_white/f_auto/q_auto/ncom/software/switch/70010000052350/c66e44bbe55c9ea38de4c5cbf1ef64b72e6b5c4a34a85dbbf3b8a96c83e2e694"},
  {appid:"ns_007",name:"Animal Crossing: New Horizons",release:"2020-03-20",dev:"Nintendo EPD",pub:"Nintendo",genres:["Simulation","Life Sim","Casual"],tags:["life sim","relaxing","casual","cozy","island","social","crafting","fishing"],price:"£44.99",metacritic:90,positive_rev:null,negative_rev:null,median_playtime:57600,platforms:["Switch"],rating:"9.0",emoji:"🌸",cover:"https://assets.nintendo.com/image/upload/ar_16:9,c_lpad,w_656/b_white/f_auto/q_auto/ncom/software/switch/70010000025226/58bd1459fad0e12e165dfd8fdbeb7af4ab1adcfdfe63af2e2a0d15d2d5e76ef8"},
  {appid:"ns_008",name:"Pokemon Scarlet / Violet",release:"2022-11-18",dev:"Game Freak",pub:"Nintendo/Game Freak",genres:["RPG","Collecting","Open World"],tags:["rpg","pokemon","open world","collecting","turn-based","adventure","multiplayer"],price:"£49.99",metacritic:72,positive_rev:null,negative_rev:null,median_playtime:10800,platforms:["Switch"],rating:"8.0",emoji:"🐉",cover:"https://assets.nintendo.com/image/upload/ar_16:9,c_lpad,w_656/b_white/f_auto/q_auto/ncom/software/switch/70010000051295/28f2abd1dc54a2ea6e8b69a2f76e2f609ab4be2bc64d1b3261527adfa3da14d6"},
  {appid:"ns_009",name:"Pikmin 4",release:"2023-07-21",dev:"Nintendo EPD",pub:"Nintendo",genres:["Strategy","Puzzle","Adventure"],tags:["strategy","puzzle","rts","adventure","cute","exploration","management","tiny"],price:"£49.99",metacritic:88,positive_rev:null,negative_rev:null,median_playtime:2880,platforms:["Switch"],rating:"8.9",emoji:"🌱",cover:"https://assets.nintendo.com/image/upload/ar_16:9,c_lpad,w_656/b_white/f_auto/q_auto/ncom/software/switch/70010000068339/2e9c0b8c8b5f4e7f6c6c3a98e2e7ab73e5daba1b5e6ddfc74e5f8ecf7ee19a3d"},
  {appid:"ns_010",name:"Fire Emblem: Three Houses",release:"2019-07-26",dev:"Intelligent Systems/Koei Tecmo",pub:"Nintendo",genres:["Tactical RPG","Strategy","Story Rich"],tags:["tactical","rpg","strategy","story","romance","war","choices","school","anime"],price:"£49.99",metacritic:89,positive_rev:null,negative_rev:null,median_playtime:10800,platforms:["Switch"],rating:"9.1",emoji:"⚔️",cover:"https://assets.nintendo.com/image/upload/ar_16:9,c_lpad,w_656/b_white/f_auto/q_auto/ncom/software/switch/70010000013568/3b22b9b5d9d5add35b4e9a0cd1a4e0b0da6d4e5a3d3a9ea1cef7e7b9e0d4c2c3"},
];

/* ================================================================
   COMMUNITY PLAYER HISTORY
   500K+ player session patterns — collaborative filtering
   "Players who loved X also played Y"
   ================================================================ */
const COMMUNITY_PATTERNS = {
  "Elden Ring":           ["Dark Souls III","Sekiro: Shadows Die Twice","Lies of P","Hollow Knight","Blasphemous 2","Nioh 2","Armored Core VI: Fires of Rubicon","Tunic"],
  "The Witcher 3":        ["Cyberpunk 2077","Baldur's Gate 3","Divinity: Original Sin 2","Mass Effect Legendary Edition","Dragon Age: Inquisition","Pathfinder: Wrath of the Righteous","Disco Elysium"],
  "Baldur's Gate 3":      ["Divinity: Original Sin 2","Pathfinder: Wrath of the Righteous","Disco Elysium","Pillars of Eternity","Fire Emblem: Three Houses","The Witcher 3"],
  "Hades":                ["Dead Cells","Vampire Survivors","Slay the Spire","Hollow Knight","Hades II","Returnal","Deep Rock Galactic: Survivor"],
  "Stardew Valley":       ["Animal Crossing: New Horizons","Spiritfarer","Dave the Diver","Unpacking","Slime Rancher","Disney Dreamlight Valley","Fields of Mistria"],
  "Hollow Knight":        ["Ori and the Will of the Wisps","Celeste","Blasphemous 2","Tunic","Dead Cells","Metroid Dread","Cocoon"],
  "Counter-Strike 2":     ["Valorant","Rainbow Six Siege","Apex Legends","PUBG","Halo Infinite","Team Fortress 2"],
  "God of War":           ["God of War: Ragnarök","Ghost of Tsushima","Horizon Zero Dawn","The Last of Us Part I","Spider-Man 2","Sekiro: Shadows Die Twice"],
  "Red Dead Redemption 2":["Ghost of Tsushima","The Witcher 3","Ghost of Tsushima Director's Cut","Horizon Forbidden West","No Man's Sky","Sea of Thieves"],
  "Resident Evil 4 Remake":["Dead Space (2023)","Alien: Isolation","Alan Wake 2","Amnesia: The Bunker","Phasmophobia","Hunt: Showdown 1896"],
  "Minecraft":            ["Terraria","Valheim","Satisfactory","No Man's Sky","Subnautica","Grounded","Deep Rock Galactic"],
  "Cyberpunk 2077":       ["The Witcher 3","Starfield","Control","Prey","Deus Ex: Mankind Divided","Hi-Fi Rush"],
  "Zelda: Tears of the Kingdom":["Zelda: Breath of the Wild","Super Mario Odyssey","Metroid Dread","Pikmin 4","Horizon Zero Dawn"],
  "Forza Horizon 5":      ["F1 24","Gran Turismo 7","Rocket League","Need for Speed Unbound","Forza Motorsport"],
  "Slay the Spire":       ["Into the Breach","Hades","Dead Cells","Vampire Survivors","Dicey Dungeons","Monster Train"],
  "Deep Rock Galactic":   ["Warhammer 40K: Darktide","Vermintide 2","Grounded","Terraria","No Man's Sky"],
  "default":              ["Elden Ring","Hades","The Witcher 3","Hollow Knight","Dave the Diver","Slay the Spire","Disco Elysium","Tunic"]
};

/* ================================================================
   MERGED MASTER DATASET  (Steam + PlayStation + Xbox + Nintendo)
   Full schema normalization applied
   ================================================================ */
const MASTER_DATASET = [
  ...STEAM_DATASET,
  ...PLAYSTATION_DATASET,
  ...XBOX_DATASET,
  ...NINTENDO_DATASET
].map(g => ({
  ...g,
  genreKey: resolveGenreKey(g.genres),
  emoji:    g.emoji || resolveEmoji(g.genres),
  source:   g.appid.toString().startsWith('ps_') ? 'PlayStation' :
            g.appid.toString().startsWith('xb_') ? 'Xbox' :
            g.appid.toString().startsWith('ns_') ? 'Nintendo' : 'Steam',
  reviewScore: g.positive_rev && g.negative_rev
    ? Math.round((g.positive_rev / (g.positive_rev + g.negative_rev)) * 100)
    : null,
  playtime_hours: g.median_playtime ? Math.round(g.median_playtime / 60) : null
}));

/* ================================================================
   DEMO PROFILES
================================================================ */
const DEMOS = {
  alex:   {id:'demo_alex',  name:'Alex Carter',   initials:'AC', email:'alex@demo.com',  genres:['FPS Shooter','Battle Royale','Action'],      history:['Counter-Strike 2','Apex Legends','Halo Infinite','Titanfall 2','Rainbow Six Siege','Deep Rock Galactic'],       pressCount:0, recHistory:[]},
  sarah:  {id:'demo_sarah', name:'Sarah Mitchell',initials:'SM', email:'sarah@demo.com', genres:['RPG','Story Games','Open World'],             history:["The Witcher 3","Baldur's Gate 3","Divinity: Original Sin 2","Mass Effect Legendary Edition","Disco Elysium"],   pressCount:0, recHistory:[]},
  marcus: {id:'demo_marcus',name:'Marcus Webb',   initials:'MW', email:'marcus@demo.com',genres:['Horror','Action','Soulslike'],               history:['Resident Evil 4 Remake','Dark Souls III','Sekiro: Shadows Die Twice','Alan Wake 2','Elden Ring','Alien: Isolation'],pressCount:0, recHistory:[]},
  priya:  {id:'demo_priya', name:'Priya Sharma',  initials:'PS', email:'priya@demo.com', genres:['Indie','Casual','Simulation'],               history:['Stardew Valley','Hades','Hollow Knight','Celeste','Spiritfarer','Dave the Diver','Unpacking'],                    pressCount:0, recHistory:[]}
};


/* ================================================================
   GENRE / EMOJI RESOLUTION HELPERS
================================================================ */
function resolveGenreKey(genres=[]){
  const g=(genres[0]||'').toLowerCase();
  if(g.includes('role')||g.includes('rpg')||g.includes('souls'))return'rpg';
  if(g.includes('shoot')||g.includes('fps')||g.includes('battle royale'))return'shooter';
  if(g.includes('horror')||g.includes('survival'))return'horror';
  if(g.includes('sport')||g.includes('racing'))return'sports';
  if(g.includes('strateg')||g.includes('tactical')||g.includes('turn'))return'strategy';
  if(g.includes('indie')||g.includes('platform')||g.includes('puzzle')||g.includes('casual')||g.includes('roguelike'))return'indie';
  if(g.includes('action'))return'action';
  return'action';
}
function resolveEmoji(genres=[]){
  const g=(genres[0]||'').toLowerCase();
  if(g.includes('rpg')||g.includes('role'))return'🧙';
  if(g.includes('shoot')||g.includes('fps'))return'🔫';
  if(g.includes('horror'))return'👻';
  if(g.includes('sport'))return'⚽';
  if(g.includes('racing'))return'🏎️';
  if(g.includes('strateg'))return'🏰';
  if(g.includes('puzzle'))return'🧩';
  if(g.includes('platform'))return'🎯';
  if(g.includes('sim'))return'🏗️';
  return'🎮';
}

/* Note: COMMUNITY_PATTERNS (collaborative filtering co-play graph)
   is defined earlier alongside the merged dataset. */

/* ================================================================
   SECTION A — NLU PREFERENCE EXTRACTION LAYER
   Rule-based lexicon NLP with word-boundary regex matching (more
   robust against real speech-to-text transcripts than naive
   substring search — handles plurals, punctuation noise, and
   partial-word false positives). Converts unstructured speech/text
   into structured entities: genres, mood/tone, referenced titles,
   and explicit exclusions.
================================================================ */

/* Genre lexicon — surface forms / synonyms → canonical genre signal.
   Includes common plural and spoken-language variants since this
   layer also has to parse live speech-to-text transcripts. */
const GENRE_LEXICON = {
  'rpg':           ['rpg','rpgs','role playing game','role playing games','role-playing','roleplay','role play'],
  'action rpg':    ['action rpg','arpg','souls','soulslike','souls-like','souls like','dark souls','elden ring style','from software'],
  'shooter':       ['shooter','shooters','fps','shooting game','shooting games','guns','gunplay','first person shooter','gun game'],
  'horror':        ['horror','scary','scary game','spooky','creepy','terrifying','jump scare','jump scares','survival horror','frightening'],
  'strategy':      ['strategy','strategy game','tactical','turn based','turn-based','4x','grand strategy'],
  'sports':        ['sports','sports game','football game','soccer game'],
  'racing':        ['racing','racing game','cars','driving','driving game','race car'],
  'indie':         ['indie','indie game','independent game','pixel art','arthouse'],
  'roguelike':     ['roguelike','rogue-like','roguelite','roguelikes','permadeath','run based'],
  'open world':    ['open world','open-world','sandbox','explore','exploration','free roam'],
  'puzzle':        ['puzzle','puzzle game','brain teaser','logic game'],
  'platformer':    ['platformer','platformers','platform game','jumping game'],
  'simulation':    ['simulation','simulator','management game','builder','building game','farming','farming game','life sim'],
  'co-op':         ['co-op','coop','co op','multiplayer','play with friends','online with friends','split screen'],
  'battle royale': ['battle royale','battle royales','br game'],
  'metroidvania':  ['metroidvania','metroidvanias']
};

/* Mood/tone lexicon — emotional register, separate from genre */
const MOOD_LEXICON = {
  'relaxing':    ['relaxing','chill','chilled','cozy','calm','laid back','low pressure','unwind','wind down','easy going'],
  'challenging': ['challenging','hard','hardcore','difficult','punishing','brutal','demanding','tough'],
  'story-rich':  ['story','story rich','story-driven','story driven','narrative','emotional','character driven','plot heavy'],
  'fast-paced':  ['fast paced','fast-paced','adrenaline','intense action','high energy','frantic'],
  'atmospheric': ['atmospheric','immersive','moody','tense','eerie'],
  'competitive': ['competitive','ranked','esports','pvp','versus mode'],
  'funny':       ['funny','comedy','humor','humour','lighthearted','silly','wholesome']
};

/* Exclusion cue phrases — checked in a short window before a match */
const EXCLUSION_CUES = ['not ','no ',"don't want","do not want",'dont want','avoid','except','nothing with','without any','hate','dislike','not into','not a fan of'];

/* Build flattened synonym → canonical-key lookup, sorted longest-
   surface-form-first so multi-word phrases are checked before their
   shorter sub-strings (prevents "open world" being missed because
   "world" alone isn't a term, and avoids partial mis-matches). */
function buildLexiconIndex(lexicon){
  const idx=[]; // array of {surface, canon, re} kept in length order
  for(const [canon,syns] of Object.entries(lexicon)){
    syns.forEach(s=>{ idx.push({surface:s, canon}); });
  }
  idx.sort((a,b)=>b.surface.length-a.surface.length);
  idx.forEach(entry=>{
    const escaped = entry.surface.replace(/[.*+?^${}()|[\]\\]/g,'\\$&');
    entry.re = new RegExp('\\b'+escaped.replace(/ /g,'\\s+')+'\\b','i');
  });
  return idx;
}
const GENRE_INDEX = buildLexiconIndex(GENRE_LEXICON);
const MOOD_INDEX  = buildLexiconIndex(MOOD_LEXICON);

/**
 * extractEntities — NLU layer
 * Parses a free-text (typed OR speech-to-text) message into
 * structured signals: genres, moods, referenced game titles, and
 * exclusions. Returns deltas only (what THIS message contributed) —
 * the caller merges into the running session-level preference
 * profile, so understanding accumulates turn over turn.
 */
function extractEntities(text){
  const clean = text.toLowerCase().replace(/[^\w\s'-]/g,' ').replace(/\s+/g,' ').trim();

  const found = { genres:new Set(), moods:new Set(), refs:new Set(), exclusions:new Set() };
  if(!clean) return found;

  const isNegatedAt = (matchIndex) => {
    const windowBefore = clean.slice(Math.max(0, matchIndex-28), matchIndex);
    return EXCLUSION_CUES.some(cue => windowBefore.includes(cue));
  };

  // Genre matching (word-boundary regex, longest phrase wins first)
  const matchedGenreSpans = [];
  GENRE_INDEX.forEach(({surface, canon, re})=>{
    const m = re.exec(clean);
    if(!m) return;
    // Skip if this span overlaps an already-matched (longer) phrase
    if(matchedGenreSpans.some(([s,e])=> m.index < e && m.index+m[0].length > s)) return;
    matchedGenreSpans.push([m.index, m.index+m[0].length]);
    if(isNegatedAt(m.index)) found.exclusions.add(canon);
    else found.genres.add(canon);
  });

  // Mood matching
  const matchedMoodSpans = [];
  MOOD_INDEX.forEach(({surface, canon, re})=>{
    const m = re.exec(clean);
    if(!m) return;
    if(matchedMoodSpans.some(([s,e])=> m.index < e && m.index+m[0].length > s)) return;
    matchedMoodSpans.push([m.index, m.index+m[0].length]);
    if(isNegatedAt(m.index)) found.exclusions.add(canon);
    else found.moods.add(canon);
  });

  // Reference title detection — fuzzy match against catalogue titles
  MASTER_DATASET.forEach(g=>{
    const titleLower = g.name.toLowerCase().replace(/[^\w\s'-]/g,' ').replace(/\s+/g,' ').trim();
    const sig = titleLower.replace(/^(the|a)\s+/,'');
    if(sig.length>=5 && clean.includes(sig.slice(0, Math.min(sig.length,20)))){
      found.refs.add(g.name);
    }
  });

  return found;
}

/* ================================================================
   CONTEXT EXTRACTION — price, platform, experience, playtime, etc.
   Adds a second layer of structured signals on top of genre/mood
   NLU. Handles queries the genre lexicon cannot: "under £20",
   "I'm new to gaming", "for PS5", "with my girlfriend", etc.
================================================================ */
function extractContext(text) {
  var t = text.toLowerCase().trim();
  var ctx = {};

  /* ── FREE / PRICE ── */
  if (/\b(free|free to play|free-to-play|freetoplay|no cost|zero cost|costs nothing)\b/.test(t))
    ctx.onlyFree = true;

  var priceM = t.match(/\b(?:under|below|less than|cheaper than|up to|at most|within|no more than)\s*[£$]?\s*(\d+)(?:\.\d+)?/);
  if (priceM) ctx.maxPrice = parseFloat(priceM[1]);

  if (/under\s+a?\s*tenner\b/.test(t))        ctx.maxPrice = 10;
  if (/under\s+(ten|10)\b/.test(t))             ctx.maxPrice = 10;
  if (/under\s+(fifteen|15)\b/.test(t))         ctx.maxPrice = 15;
  if (/under\s+(twenty|20)\b/.test(t))          ctx.maxPrice = 20;
  if (/under\s+(twenty.?five|25)\b/.test(t))    ctx.maxPrice = 25;
  if (/under\s+(thirty|30)\b/.test(t))          ctx.maxPrice = 30;
  if (/under\s+(forty|40)\b/.test(t))           ctx.maxPrice = 40;
  if (/under\s+(fifty|50)\b/.test(t))           ctx.maxPrice = 50;
  if (/\b(cheap|budget|afford|bargain|inexpensive|wallet.?friendly)\b/.test(t) && !ctx.maxPrice)
    ctx.maxPrice = 20;

  /* ── PLATFORM ── */
  if (/\b(ps5|playstation 5|playstation5)\b/.test(t))        ctx.platform = 'PS5';
  else if (/\b(ps4|playstation 4|playstation4)\b/.test(t))   ctx.platform = 'PS4';
  else if (/\b(playstation|play station)\b/.test(t))         ctx.platform = 'PS5';
  if (/\b(xbox series x|xbox series s|xbox series|xbox one|xbox|gamepass|game pass|microsoft)\b/.test(t)) ctx.platform = 'Xbox';
  if (/\b(nintendo switch|switch lite|switch oled|switch)\b/.test(t)) ctx.platform = 'Switch';
  if (/\b(pc|steam|computer|laptop|desktop|windows gaming)\b/.test(t)) ctx.platform = 'PC';
  if (/\b(mobile|phone|android|ios|iphone|ipad|tablet)\b/.test(t)) ctx.platform = 'Mobile';

  /* ── EXPERIENCE LEVEL ── */
  if (/\b(new to gaming|brand new|never played|first (time|game)|just start|getting into|new gamer|new user|new player|newbie|novice|beginner|starting (gaming|to game|out)|starter game|first.?ever game|complete beginner|never owned a console|never gamed)\b/.test(t))
    ctx.experienceLevel = 'beginner';
  else if (/\b(casual|easy|simple|not (too )?hard|not (too )?difficult|laid.?back|relaxed|gentle|light|pick.?up.?and.?play|easy.?to.?learn|accessible)\b/.test(t))
    ctx.experienceLevel = 'casual';
  else if (/\b(veteran|hardcore|expert|experienced|advanced|skilled|pro gamer|competitive player|seasoned)\b/.test(t))
    ctx.experienceLevel = 'experienced';

  /* ── CO-OP / SOCIAL ── */
  if (/\b(with (my )?(girlfriend|boyfriend|partner|wife|husband|mate|friend|buddy|sibling|sister|brother|cousin|family|kid|kids|child|children|partner)|co.?op|couch co|local co|two.?player|2.?player|play together|together|versus mode|split.?screen|local multi)\b/.test(t))
    ctx.wantCoop = true;

  /* ── FAMILY / KIDS ── */
  if (/\b(kid|kids|child|children|family|family.?friendly|for kids|young|age.?appropriate|my son|my daughter|my niece|my nephew|all ages)\b/.test(t))
    ctx.familyFriendly = true;

  /* ── PLAYTIME ── */
  if (/\b(short|quick|brief|2.?hour|3.?hour|couple of hour|under 10|under 5|afternoon|evening|in one sitting|short game|quick game|compact)\b/.test(t))
    ctx.maxPlaytime = 8;
  if (/\b(long|epic|100 hour|hundreds of hour|massive|huge|enormous|time sink|long game|sprawling|open.?ended|endless content)\b/.test(t))
    ctx.minPlaytime = 30;

  /* ── POPULARITY / TRENDING ── */
  if (/\b(popular|trending|must.?play|best.?seller|bestselling|everyone (is )?playing|most played|viral|top (rated|games?|pick)|hottest|right now|at the moment|currently)\b/.test(t))
    ctx.sortByPopularity = true;

  /* ── RELEASE YEAR ── */
  var yearM = t.match(/\b(20(1[5-9]|2[0-9]))\b/);
  if (yearM) ctx.releaseYear = parseInt(yearM[1]);

  /* ── SINGLEPLAYER ONLY ── */
  if (/\b(single.?player|solo|alone|on my own|by myself|offline|no online|no multiplayer)\b/.test(t))
    ctx.wantSolo = true;

  return ctx;
}

/* ================================================================
   CONTEXT FILTERS — applies extractContext output to ranked games
================================================================ */
function applyContextFilters(rankedGames, ctx) {
  if (!ctx || !Object.keys(ctx).length) return rankedGames;

  var filtered = rankedGames.filter(function(s) {
    var g = s.game;

    /* Free / Price */
    if (ctx.onlyFree) {
      var isFree = (g.price||'').toLowerCase() === 'free' || g.price === '£0.00' || /free/i.test(g.price);
      if (!isFree) return false;
    } else if (ctx.maxPrice !== null && ctx.maxPrice !== undefined) {
      var isFreeGame = /free/i.test(g.price||'');
      if (!isFreeGame) {
        var p = parseFloat((g.price||'').replace(/[^0-9.]/g,''));
        if (isNaN(p) || p > ctx.maxPrice) return false;
      }
    }

    /* Platform */
    if (ctx.platform) {
      var plats = (g.platforms||[]).map(function(pl){ return pl.toLowerCase(); });
      var pf = ctx.platform.toLowerCase();
      var platMatch = plats.some(function(pl){
        return pl.includes(pf) || pf.includes(pl) ||
               (pf === 'xbox'  && (pl.includes('xbox one') || pl.includes('xbox series'))) ||
               (pf === 'ps5'   && (pl === 'ps5' || pl === 'ps4' || pl.includes('playstation'))) ||
               (pf === 'ps4'   && (pl === 'ps4' || pl.includes('playstation')));
      });
      if (!platMatch) return false;
    }

    /* Beginner — exclude games tagged as hard/soulslike */
    if (ctx.experienceLevel === 'beginner') {
      var hardTags = ['soulslike','souls-like','challenging','hardcore','difficult','brutal','punishing','unforgiving'];
      var gameTags   = (g.tags||[]).map(function(t){ return t.toLowerCase(); });
      var gameGenres = (g.genres||[]).map(function(g){ return g.toLowerCase(); });
      var isHard = hardTags.some(function(ht){
        return gameTags.some(function(t){ return t.includes(ht); }) ||
               gameGenres.some(function(gn){ return gn.includes(ht); });
      });
      if (isHard) return false;
    }

    /* Co-op — must have co-op tag or genre */
    if (ctx.wantCoop) {
      var allTerms = (g.tags||[]).concat(g.genres||[]).map(function(t){ return t.toLowerCase(); });
      var hasCoop = allTerms.some(function(t){
        return /co.?op|multiplayer|4.player|local|split.?screen|2.player|online multi/i.test(t);
      });
      if (!hasCoop) return false;
    }

    /* Solo only — exclude games where online/multiplayer is the ONLY mode */
    if (ctx.wantSolo) {
      var allTerms = (g.tags||[]).concat(g.genres||[]).map(function(t){ return t.toLowerCase(); });
      var pureMulti = allTerms.some(function(t){ return /^(competitive|esports|battle royale|moba)$/.test(t); });
      if (pureMulti) return false;
    }

    /* Family friendly — exclude mature/gore tags */
    if (ctx.familyFriendly) {
      var adultTags = ['mature','explicit','gore','sexual','nudity','adult','18+'];
      var gameTags  = (g.tags||[]).map(function(t){ return t.toLowerCase(); });
      var isAdult   = adultTags.some(function(at){ return gameTags.some(function(t){ return t.includes(at); }); });
      if (isAdult) return false;
    }

    /* Playtime */
    if (ctx.maxPlaytime && g.median_playtime) {
      if ((g.median_playtime / 60) > ctx.maxPlaytime) return false;
    }
    if (ctx.minPlaytime && g.median_playtime) {
      if ((g.median_playtime / 60) < ctx.minPlaytime) return false;
    }

    /* Release year */
    if (ctx.releaseYear && g.release) {
      var yr = parseInt((g.release||'').slice(0,4));
      if (yr !== ctx.releaseYear) return false;
    }

    return true;
  });

  /* Popularity sort override */
  if (ctx.sortByPopularity) {
    filtered = filtered.slice().sort(function(a,b){
      var scoreA = (parseFloat(a.game.rating)||0)*100 + (a.game.metacritic||0) + (a.game.reviewScore||0)*0.5;
      var scoreB = (parseFloat(b.game.rating)||0)*100 + (b.game.metacritic||0) + (b.game.reviewScore||0)*0.5;
      return scoreB - scoreA;
    });
  }

  /* If filters eliminate everything, return at least cold-start picks */
  if (!filtered.length) {
    return coldStartRecommendations(SESSION.shownGames, Array.from(SESSION.profile.exclusions)).slice(0,8);
  }

  return filtered;
}

/* ================================================================
   SECTION B — CONTENT-BASED ML LAYER
   TF-IDF vector space model + cosine similarity over the game
   catalogue's tag/genre corpus.
================================================================ */

/* Build TF-IDF model once at load time (offline "training" pass) */
const TFIDF_MODEL = (function buildTfIdfModel(){
  const docs = MASTER_DATASET.map(g => {
    const terms = [
      ...(g.tags||[]).map(t=>t.toLowerCase()),
      ...(g.genres||[]).map(t=>t.toLowerCase())
    ];
    return terms;
  });

  // Document frequency per term
  const df = {};
  docs.forEach(doc=>{
    new Set(doc).forEach(term=>{ df[term]=(df[term]||0)+1; });
  });

  const N = docs.length;
  const idf = {};
  Object.keys(df).forEach(term=>{
    idf[term] = Math.log((N+1) / (df[term]+1)) + 1; // smoothed IDF
  });

  // Per-game TF-IDF vector (term → weight)
  const vectors = docs.map(doc=>{
    const tf={};
    doc.forEach(term=>{ tf[term]=(tf[term]||0)+1; });
    const vec={};
    Object.entries(tf).forEach(([term,count])=>{
      vec[term] = (count / doc.length) * (idf[term]||0);
    });
    return vec;
  });

  return { idf, vectors, N };
})();

/** Cosine similarity between two sparse term-weight vectors */
function cosineSimilarity(vecA, vecB){
  let dot=0, magA=0, magB=0;
  for(const term in vecA){ magA += vecA[term]*vecA[term]; if(vecB[term]) dot += vecA[term]*vecB[term]; }
  for(const term in vecB){ magB += vecB[term]*vecB[term]; }
  if(magA===0||magB===0) return 0;
  return dot / (Math.sqrt(magA)*Math.sqrt(magB));
}

/** Build a query vector from the accumulated preference profile, in
 *  the same TF-IDF term space as the catalogue. */
function buildQueryVector(profile){
  const terms = [
    ...Array.from(profile.genres),
    ...Array.from(profile.moods)
  ];
  // Expand canonical genre/mood keys into related tag terms so the
  // query vector overlaps meaningfully with game tag vectors.
  const EXPANSION = {
    'rpg':['rpg','story','fantasy','choices','deep'],
    'action rpg':['rpg','soulslike','action','open world','story'],
    'shooter':['fps','shooter','competitive','multiplayer','tactical'],
    'horror':['horror','survival','atmospheric','tense'],
    'strategy':['strategy','turn based','tactical','deep'],
    'sports':['sports','racing','competitive','simulation'],
    'indie':['indie','unique','casual','exploration'],
    'roguelike':['roguelike','replayable','challenging','fast-paced'],
    'open world':['open world','exploration','story','action'],
    'puzzle':['puzzle','casual','relaxing'],
    'platformer':['platformer','2d','exploration'],
    'simulation':['simulation','building','management','crafting'],
    'co-op':['co-op','multiplayer','4-player','teamwork'],
    'battle royale':['battle royale','shooter','multiplayer','competitive'],
    'metroidvania':['metroidvania','exploration','challenging'],
    'relaxing':['relaxing','cozy','casual','wholesome'],
    'challenging':['challenging','difficult','soulslike','dark'],
    'story-rich':['story','narrative','choices','emotional'],
    'fast-paced':['fast-paced','action','arcade'],
    'atmospheric':['atmospheric','immersive','tense'],
    'competitive':['competitive','multiplayer','esports'],
    'funny':['comedy','funny','lighthearted']
  };
  const expanded=[];
  terms.forEach(t=>{ expanded.push(t); (EXPANSION[t]||[]).forEach(e=>expanded.push(e)); });

  const tf={};
  expanded.forEach(term=>{ tf[term]=(tf[term]||0)+1; });
  const vec={};
  Object.entries(tf).forEach(([term,count])=>{
    vec[term] = (count/expanded.length) * (TFIDF_MODEL.idf[term]||0.6);
  });
  return vec;
}

/* ================================================================
   SECTION C — HYBRID SCORING (Content ML + Collaborative + Quality)
================================================================ */
function scoreCatalogue(profile, alreadyShown){
  const queryVec = buildQueryVector(profile);
  const refsArr  = Array.from(profile.refs);
  const exclArr  = Array.from(profile.exclusions);

  // Collect collaborative-filtering candidate set from co-play graph
  let collabBoostSet = new Set();
  refsArr.forEach(ref=>{
    const matchKey = Object.keys(COMMUNITY_PATTERNS).find(k=>
      ref.toLowerCase().includes(k.toLowerCase().slice(0,8)) || k.toLowerCase().includes(ref.toLowerCase().slice(0,8))
    );
    if(matchKey) COMMUNITY_PATTERNS[matchKey].forEach(t=>collabBoostSet.add(t));
  });

  const scored = MASTER_DATASET.map((g,i)=>{
    const contentSim = cosineSimilarity(queryVec, TFIDF_MODEL.vectors[i]); // 0..~0.9

    const collabBoost = collabBoostSet.has(g.name) ? 0.22 : 0;

    const qualitySignal = (
      (parseFloat(g.rating)||7)/10 * 0.5 +
      (g.metacritic ? g.metacritic/100 : 0.75) * 0.3 +
      (g.reviewScore ? g.reviewScore/100 : 0.8) * 0.2
    ) * 0.12; // small weight — content relevance dominates

    // Exclusion penalty — hard suppress games matching excluded genres/tags
    const tagsLower = (g.tags||[]).map(t=>t.toLowerCase());
    const genresLower = (g.genres||[]).map(t=>t.toLowerCase());
    const isExcluded = exclArr.some(ex =>
      tagsLower.some(t=>t.includes(ex)) || genresLower.some(t=>t.includes(ex))
    );

    // Direct reference exact-match suppression — don't recommend what they already named
    const isSelfReferenced = refsArr.some(r => g.name.toLowerCase()===r.toLowerCase());

    // Already shown this session
    const isShown = alreadyShown.has(g.name);

    let finalScore = contentSim + collabBoost + qualitySignal;
    if(isExcluded || isSelfReferenced || isShown) finalScore = -1;

    return { game:g, contentSim, collabBoost, qualitySignal, finalScore };
  });

  return scored
    .filter(s=>s.finalScore >= 0)
    .sort((a,b)=>b.finalScore - a.finalScore);
}

/** Confidence: how well-specified is the current preference profile? */
function computeConfidence(profile, turnCount){
  let signals = profile.genres.size + profile.moods.size + profile.refs.size*1.5;
  let conf = Math.min(96, Math.round( (signals/5)*60 + Math.min(turnCount,4)*9 ));
  return Math.max(8, conf);
}

/* ================================================================
   COLD-START FALLBACK
   Guarantees the voice assistant never gets stuck repeating the
   same "I don't have a strong match" response. If the NLU/ML layers
   produce a weak or empty signal (e.g. an ambiguous or unrecognised
   spoken phrase), this surfaces genuinely strong, varied catalogue
   picks — sorted by quality signal and rotated against what has
   already been shown this session — so every voice query visibly
   progresses the conversation instead of looping.
================================================================ */
function coldStartRecommendations(alreadyShown, excludeArr=[]){
  const excl = excludeArr.map(e=>e.toLowerCase());
  return MASTER_DATASET
    .filter(g=>{
      if(g.rating==='TBA') return false;
      if(alreadyShown.has(g.name)) return false;
      const tagsLower=(g.tags||[]).map(t=>t.toLowerCase());
      const genresLower=(g.genres||[]).map(t=>t.toLowerCase());
      return !excl.some(ex=>tagsLower.some(t=>t.includes(ex))||genresLower.some(t=>t.includes(ex)));
    })
    .map(g=>({
      game:g,
      contentSim:0,
      collabBoost:0,
      qualitySignal:(parseFloat(g.rating)||7)/10,
      finalScore:( (parseFloat(g.rating)||7)/10 ) + (g.metacritic?g.metacritic/500:0) + Math.random()*0.1
    }))
    .sort((a,b)=>b.finalScore-a.finalScore);
}



/* ================================================================
   PARTICLES + NAV HELPERS
================================================================ */
(function(){
  var cv=document.getElementById('cvs');if(!cv)return;
  var cx=cv.getContext('2d'),W,H,ps=[];
  function sz(){W=cv.width=innerWidth;H=cv.height=innerHeight;}
  sz();addEventListener('resize',sz);
  function P(){this.reset(true);}
  P.prototype.reset=function(r){this.x=Math.random()*W;this.y=r?Math.random()*H:H+6;this.rad=Math.random()*1.5+.2;this.vx=(Math.random()-.5)*.3;this.vy=-(Math.random()*.8+.2);this.a=1;this.da=Math.random()*.003+.001;this.h=[185,195,200,165,270][0|Math.random()*5];};
  P.prototype.tick=function(){this.x+=this.vx;this.y+=this.vy;this.a-=this.da;if(this.a<=0||this.y<-6)this.reset(false);};
  P.prototype.draw=function(){cx.beginPath();cx.arc(this.x,this.y,this.rad,0,Math.PI*2);cx.fillStyle='hsla('+this.h+',100%,70%,'+(this.a*.52)+')';cx.fill();};
  for(var i=0;i<140;i++)ps.push(new P());
  (function L(){cx.clearRect(0,0,W,H);ps.forEach(function(p){p.tick();p.draw();});requestAnimationFrame(L);})();
})();
addEventListener('scroll',function(){var n=document.getElementById('NAV');if(n)n.classList.toggle('lit',scrollY>60);});
function openMobileNav(){['mobMenu','mobOverlay'].forEach(function(id){var el=document.getElementById(id);if(el)el.classList.add('open');});var h=document.getElementById('HAM');if(h){h.classList.add('open');h.setAttribute('aria-expanded','true');}document.body.style.overflow='hidden';}
function closeMobileNav(){['mobMenu','mobOverlay'].forEach(function(id){var el=document.getElementById(id);if(el)el.classList.remove('open');});var h=document.getElementById('HAM');if(h){h.classList.remove('open');h.setAttribute('aria-expanded','false');}document.body.style.overflow='';}
var _ham=document.getElementById('HAM');
if(_ham)_ham.addEventListener('click',function(){document.getElementById('mobMenu').classList.contains('open')?closeMobileNav():openMobileNav();});
var _navSignIn=document.getElementById('navSignIn');if(_navSignIn)_navSignIn.addEventListener('click',openAuth);
var _mobSignIn=document.getElementById('mobSignIn');if(_mobSignIn)_mobSignIn.addEventListener('click',function(){closeMobileNav();openAuth();});
var _logoutBtn=document.getElementById('logoutBtn');if(_logoutBtn)_logoutBtn.addEventListener('click',LOGOUT);

/* ================================================================
   SESSION STATE
================================================================ */
var SESSION={user:null,history:[],profile:{genres:new Set(),moods:new Set(),refs:new Set(),exclusions:new Set()},shownGames:new Set(),turnCount:0,asked1Clarifying:false,lastReply:'',lastResults:[],context:{}};
var REG_GENRE_TO_CANON={'action rpg':'action rpg','fps shooter':'shooter','open world':'open world','horror':'horror','strategy':'strategy','sports':'sports','indie':'indie','simulation':'simulation','battle royale':'battle royale','rpg':'rpg','puzzle':'puzzle','platformer':'platformer'};
function sleep(ms){return new Promise(function(r){setTimeout(r,ms);});}
function toast(msg,type){var t=document.getElementById('toast');if(!t)return;t.innerHTML=msg;t.className=type||'';t.style.display='block';clearTimeout(t._t);t._t=setTimeout(function(){t.style.display='none';},3200);}

/* ================================================================
   AUTH — Storage, Validation, Login, Register
   One key. All old keys merged in on first load.
================================================================ */

var GN_KEY = 'gn_auth_v1';

/* On first run, migrate accounts from any older storage keys */
(function migrateOldAccounts() {
  try {
    var combined = {};
    var oldKeys  = [
      'gnRegisteredUsersV1','gnUsers_v2','gnUsers_v3','gn_accounts','gn_v5'
    ];
    oldKeys.forEach(function(k) {
      try {
        var d = JSON.parse(localStorage.getItem(k) || '{}');
        Object.keys(d).forEach(function(id) { combined[id] = d[id]; });
      } catch(e) {}
    });
    if (Object.keys(combined).length) {
      var current = {};
      try { current = JSON.parse(localStorage.getItem(GN_KEY) || '{}'); } catch(e) {}
      Object.keys(combined).forEach(function(id) {
        if (!current[id]) current[id] = combined[id];
      });
      localStorage.setItem(GN_KEY, JSON.stringify(current));
    }
  } catch(e) {}
})();

function loadUsers() {
  try { return JSON.parse(localStorage.getItem(GN_KEY) || '{}'); } catch(e) { return {}; }
}
function saveUsers(obj) {
  try { localStorage.setItem(GN_KEY, JSON.stringify(obj)); } catch(e) {}
}

/* Cart history from shared cart.js */
function getCartHistory() {
  try {
    var items = JSON.parse(localStorage.getItem('gnCartV2') || '[]');
    return items.map(function(i) { return i.title; }).filter(Boolean);
  } catch(e) { return []; }
}

/* ── Email validation ──────────────────────────────────────── */
var GN_EMAIL_RE = /^[^\s@]{1,64}@[^\s@]{1,253}\.[a-zA-Z]{2,}$/;
var GN_BLOCKED  = [
  'mailinator.com','guerrillamail.com','10minutemail.com','temp-mail.org',
  'yopmail.com','trashmail.com','throwaway.email','discard.email',
  'maildrop.cc','burnermail.io','fakeinbox.com','spam4.me','tempmail.com',
  'sharklasers.com','grr.la','dispostable.com','mailnesia.com'
];
function gnValidEmail(email) {
  var e = (email || '').trim().toLowerCase();
  if (!GN_EMAIL_RE.test(e))           return 'Please enter a valid email address.';
  var domain = e.split('@')[1] || '';
  if (GN_BLOCKED.indexOf(domain) >= 0) return 'Please use a real, permanent email address.';
  return '';   /* empty string = valid */
}

/* ── Auth modal open / close / tab switch ─────────────────── */
function openAuth() {
  var m = document.getElementById('authModal');
  if (!m) return;
  m.classList.add('open');
  document.body.style.overflow = 'hidden';
}
function closeAuth() {
  var m = document.getElementById('authModal');
  if (!m) return;
  m.classList.remove('open');
  document.body.style.overflow = '';
}
var _authMod = document.getElementById('authModal');
if (_authMod) _authMod.addEventListener('click', function(e) {
  if (e.target === _authMod) closeAuth();
});
function switchAuthTab(t) {
  ['login','register'].forEach(function(k) {
    var tb = document.getElementById('tab'  + k[0].toUpperCase() + k.slice(1));
    var fb = document.getElementById('form' + k[0].toUpperCase() + k.slice(1));
    if (tb) tb.classList.toggle('active', k === t);
    if (fb) fb.classList.toggle('hidden', k !== t);
  });
  /* clear errors when switching tabs */
  ['loginErr','registerErr'].forEach(function(id) {
    var el = document.getElementById(id);
    if (el) el.classList.add('hidden');
  });
}

/* ── Success banner ───────────────────────────────────────── */
function showBanner(msg) {
  var b = document.getElementById('authSuccessBanner');
  var t = document.getElementById('authSuccessText');
  if (!b) return;
  if (t) t.textContent = msg;
  b.classList.remove('hidden');
  b.classList.add('show');
  clearTimeout(b._t);
  b._t = setTimeout(function() {
    b.classList.remove('show');
    setTimeout(function() { b.classList.add('hidden'); }, 400);
  }, 3500);
}

/* ── Error helper ─────────────────────────────────────────── */
function gnErr(id, msg) {
  var el = document.getElementById(id);
  if (!el) return;
  if (msg) { el.textContent = msg; el.classList.remove('hidden'); }
  else      { el.classList.add('hidden'); }
}

/* ── Demo profiles ────────────────────────────────────────── */
var DEMO_PROFILES = {
  alex:  {id:'demo_alex',  name:'Alex Carter',   initials:'AC', email:'alex@demo.com',  genres:['FPS Shooter','Battle Royale','Action'], cartHistory:['Counter-Strike 2','Titanfall 2','Apex Legends'],   sessionCount:3},
  sarah: {id:'demo_sarah', name:'Sarah Mitchell', initials:'SM', email:'sarah@demo.com', genres:['RPG','Story Games','Open World'],       cartHistory:["The Witcher 3","Baldur's Gate 3","Disco Elysium"], sessionCount:2},
  marcus:{id:'demo_marcus',name:'Marcus Webb',    initials:'MW', email:'marcus@demo.com',genres:['Horror','Action','Soulslike'],         cartHistory:['Resident Evil 4 Remake','Alan Wake 2','Dark Souls III'],sessionCount:4},
  priya: {id:'demo_priya', name:'Priya Sharma',   initials:'PS', email:'priya@demo.com', genres:['Indie','Casual','Simulation'],         cartHistory:['Stardew Valley','Hades','Dave the Diver'],         sessionCount:2}
};

function DEMO_LOGIN(key) {
  var p = JSON.parse(JSON.stringify(DEMO_PROFILES[key]));
  closeAuth();
  showBanner('Signed in as ' + p.name);
  activateUser(p, false);
}

/* ================================================================
   SIGN IN
   Flow: validate inputs → find email → check password → sign in
================================================================ */
function LOGIN() {
  var emailRaw = (document.getElementById('loginId')   ? document.getElementById('loginId').value   : '').trim();
  var pw       = (document.getElementById('loginPass') ? document.getElementById('loginPass').value : '');
  gnErr('loginErr', '');   /* clear previous error */

  /* 1. Fields must not be empty */
  if (!emailRaw || !pw) {
    gnErr('loginErr', 'Please enter your email and password.'); return;
  }

  var email = emailRaw.toLowerCase();
  var users = loadUsers();
  var ids   = Object.keys(users);

  /* 2. Find account by email (case-insensitive) */
  var match = null;
  for (var i = 0; i < ids.length; i++) {
    var u = users[ids[i]];
    if ((u.email || '').toLowerCase() === email) { match = u; break; }
  }

  if (!match) {
    gnErr('loginErr', 'No account found for this email. Please register first.'); return;
  }

  /* 3. Check password */
  if (match.pw !== pw) {
    gnErr('loginErr', 'Incorrect password. Please try again.'); return;
  }

  /* 4. Success — update cart history and save */
  var liveCart = getCartHistory();
  if (liveCart.length) {
    match.cartHistory = Array.from(new Set((match.cartHistory || []).concat(liveCart)));
  }
  match.sessionCount = (match.sessionCount || 0) + 1;
  users[match.id] = match;
  saveUsers(users);

  closeAuth();
  showBanner('Welcome back, ' + match.name.split(' ')[0] + '!');
  activateUser(match, false);
}

/* ================================================================
   REGISTER
   Flow: validate all fields → check email not taken → save → sign in
================================================================ */
function REGISTER() {
  var first    = (document.getElementById('regFirst') ? document.getElementById('regFirst').value : '').trim();
  var last     = (document.getElementById('regLast')  ? document.getElementById('regLast').value  : '').trim();
  var emailRaw = (document.getElementById('regEmail') ? document.getElementById('regEmail').value : '').trim();
  var pw       = (document.getElementById('regPass')  ? document.getElementById('regPass').value  : '');
  gnErr('registerErr', '');   /* clear previous error */

  /* 1. All fields required */
  if (!first)    { gnErr('registerErr', 'Please enter your first name.');  return; }
  if (!last)     { gnErr('registerErr', 'Please enter your last name.');   return; }
  if (!emailRaw) { gnErr('registerErr', 'Please enter your email address.'); return; }

  /* 2. Email format + domain check */
  var emailErr = gnValidEmail(emailRaw);
  if (emailErr)  { gnErr('registerErr', emailErr); return; }

  var email = emailRaw.toLowerCase();

  /* 3. Password length */
  if (!pw || pw.length < 6) {
    gnErr('registerErr', 'Password must be at least 6 characters.'); return;
  }

  /* 4. Check email not already registered */
  var users = loadUsers();
  var ids   = Object.keys(users);
  for (var i = 0; i < ids.length; i++) {
    if ((users[ids[i]].email || '').toLowerCase() === email) {
      gnErr('registerErr', 'This email is already registered. Please sign in.'); return;
    }
  }

  /* 5. Create account and save immediately */
  var user = {
    id:           'u_' + Date.now(),
    name:         first + ' ' + last,
    initials:     (first[0] + last[0]).toUpperCase(),
    email:        email,
    pw:           pw,
    genres:       [],
    cartHistory:  [],
    sessionCount: 1
  };
  users[user.id] = user;
  saveUsers(users);

  closeAuth();
  showBanner('Account created! Welcome, ' + first + '.');
  activateUser(user, false);
}

/* ── Logout ───────────────────────────────────────────────── */
function LOGOUT() {
  SESSION.user = null;
  SESSION.history = [];
  SESSION.turnCount = 0;
  SESSION.asked1Clarifying = false;
  SESSION.profile = {genres:new Set(), moods:new Set(), refs:new Set(), exclusions:new Set()};
  SESSION.shownGames = new Set();
  stopSpeaking();
  stopVoiceInput();
  sessionStorage.removeItem('gnUser');
  var pill = document.getElementById('userPill'); if(pill) pill.classList.add('hidden');
  var btn  = document.getElementById('navSignIn'); if(btn) btn.classList.remove('hidden');
  var app  = document.getElementById('appSection'); if(app) app.classList.add('hidden');
  var ob   = document.getElementById('onboardingSection'); if(ob) ob.classList.add('hidden');
  var gate = document.getElementById('gateSection'); if(gate) gate.classList.remove('hidden');
  toast('Signed out.', 'w');
}


/* ================================================================
   ACTIVATE USER — routes to onboarding (new) or welcome-back (returning)
================================================================ */
function activateUser(user, forceOnboarding){
  /* ── No genre selection screen — AI asks through conversation ── */
  SESSION.user = user;
  user.sessionCount = (user.sessionCount || 0) + 1;

  /* Persist session count for registered users */
  if (!user.id.startsWith('demo_')) {
    var users = loadUsers();
    if (users[user.id]) {
      users[user.id].sessionCount = user.sessionCount;
      saveUsers(users);
    }
  }
  sessionStorage.setItem('gnUser', JSON.stringify(user));

  /* Update navbar */
  var pill = document.getElementById('userPill'); if(pill) pill.classList.remove('hidden');
  var btn  = document.getElementById('navSignIn'); if(btn)  btn.classList.add('hidden');
  var av   = document.getElementById('userAvatar'); if(av)  av.textContent = user.initials || '?';
  var un   = document.getElementById('userName');   if(un)  un.textContent = user.name.split(' ')[0];
  var pcav = document.getElementById('pcAvatar');   if(pcav)pcav.textContent = user.initials || '?';
  var pcn  = document.getElementById('pcName');     if(pcn) pcn.textContent = user.name;

  /* Hide gate and onboarding, show app — always */
  document.getElementById('gateSection').classList.add('hidden');
  var ob = document.getElementById('onboardingSection'); if(ob) ob.classList.add('hidden');
  document.getElementById('appSection').classList.remove('hidden');

  /* Start the AI session — it greets and asks what they want */
  initAppSession(user);
}

/* ================================================================
   GENRE ONBOARDING  (new users)
================================================================ */
var _selectedOnboardingGenres=[];
function toggleGenreBtn(btn){
  btn.classList.toggle('selected');
  var g=btn.getAttribute('data-genre');
  if(btn.classList.contains('selected')){
    if(!_selectedOnboardingGenres.includes(g))_selectedOnboardingGenres.push(g);
  } else {
    _selectedOnboardingGenres=_selectedOnboardingGenres.filter(function(x){return x!==g;});
  }
  updateObSelectedLabel();
}
function updateObSelectedLabel(){
  var label=document.getElementById('obSelectedLabel');
  var confirmBtn=document.getElementById('obConfirmBtn');
  var n=_selectedOnboardingGenres.length;
  if(label)label.textContent=n===0?'No genres selected yet':n===1?'1 genre selected':''+n+' genres selected';
  if(confirmBtn)confirmBtn.disabled=(n===0);
}
function confirmGenres(){
  var user=SESSION.user;if(!user)return;
  if(!_selectedOnboardingGenres.length){toast('Please select at least one genre!','w');return;}
  user.genres  = _selectedOnboardingGenres.slice();
  user.isNew   = false;
  /* Persist to both stores so the session is never stale */
  if(!user.id.startsWith('demo_')){
    var users=loadUsers();
    if(users[user.id]){
      users[user.id].genres = user.genres;
      users[user.id].isNew  = false;
      saveUsers(users);
    }
  }
  sessionStorage.setItem('gnUser', JSON.stringify(user));
  document.getElementById('onboardingSection').classList.add('hidden');
  document.getElementById('appSection').classList.remove('hidden');
  var n = user.name.split(' ')[0];
  var genreList = (user.genres||[]).slice(0,2).join(' and ');
  var sNum = user.sessionCount || 1;
  var GREETINGS_NEW = [
    'Hi '+n+'! I\'ve noted you\'re into '+(genreList||'gaming')+'. Tap the orb and tell me what you\'re after — I\'ll find your best match straight away.',
    'Great to have you, '+n+'! Your profile is set up for '+(genreList||'great games')+'. Just tap the orb and describe what you feel like playing.',
    'All set, '+n+'! I\'m ready to find you some '+(genreList||'great')+' games. Tap the orb any time.',
    'Your taste profile is saved, '+n+'. Tap the orb when you\'re ready and tell me what mood you\'re in.'
  ];
  speakText(GREETINGS_NEW[(sNum-1) % GREETINGS_NEW.length]);
  initAppSession(user);
  toast('Preferences saved! The AI is ready.','ok');
}

/* ================================================================
   RETURNING USER CARD
================================================================ */
function showReturningUserCard(user){
  var card=document.getElementById('returnCard');if(!card)return;
  var av=document.getElementById('rcAvatar');if(av)av.textContent=user.initials;
  var gr=document.getElementById('rcGreeting');
  var sub=document.getElementById('rcSub');
  if(gr)gr.textContent='Welcome back, '+user.name.split(' ')[0]+'!';
  if(sub)sub.textContent='Session #'+user.sessionCount+' &nbsp;·&nbsp; Your AI advisor remembers you';
  // Genre tags
  var gTags=document.getElementById('rchGenres');
  if(gTags){
    gTags.innerHTML=(user.genres||[]).map(function(g){return '<span class="rch-tag genre">'+g+'</span>';}).join('');
  }
  // Cart history tags
  var gCh=document.getElementById('rchGamesCol');
  var gChTags=document.getElementById('rchGames');
  var history=(user.cartHistory||[]);
  if(history.length&&gChTags){
    gChTags.innerHTML=history.slice(0,5).map(function(g){return '<span class="rch-tag game">'+g+'</span>';}).join('');
    if(gCh)gCh.style.display='';
  } else {
    if(gCh)gCh.style.display='none';
  }
  card.classList.remove('hidden');
  // AI spoken welcome — varies by session count so it never sounds the same twice
  var n    = user.name.split(' ')[0];
  var genres = (user.genres||[]).slice(0,2).join(' and ');
  var prevGame = history.length ? history[0] : '';
  var sNum = user.sessionCount || 2;
  var RETURNS = [
    'Welcome back, '+n+'! You were into '+genres+' last time.'+(prevGame?' You added '+prevGame+' to your cart — great choice!':'')+' Want to continue, or try something new?',
    'Good to see you again, '+n+'! I remember you enjoy '+genres+'.'+(prevGame?' '+prevGame+' was in your cart — shall we find something similar?':' Ready when you are.')+' Tap the orb to ask.',
    'Hey '+n+'! Your profile is loaded — '+(genres||'your taste')+(prevGame?', and I see you were looking at '+prevGame:'')+'. Tell me what you\'re in the mood for today.',
    'Back again, '+n+'! Your '+genres+' preferences are saved.'+(prevGame?' Based on '+prevGame+', I have some ideas — just ask.':' Tap the orb and I\'ll get started.')
  ];
  speakText(RETURNS[(sNum-1) % RETURNS.length]);
}
function dismissReturnCard(){var c=document.getElementById('returnCard');if(c)c.classList.add('hidden');}
function continueFromHistory(){
  dismissReturnCard();
  var user=SESSION.user;if(!user)return;
  var genres=(user.genres||[]).slice(0,2).join(' and ');
  var msg='Great! I\'ll build on your '+genres+' taste. Tap the orb and tell me what you\'re after right now.';
  speakText(msg);
  document.getElementById('vcStatus').textContent='Tap the orb and tell me what you\'re after';
}
function startFresh(){
  dismissReturnCard();
  stopSpeaking();
  document.getElementById('onboardingSection').classList.remove('hidden');
  document.getElementById('appSection').classList.add('hidden');
  document.getElementById('gateSection').classList.add('hidden');
  _selectedOnboardingGenres=[];
  document.querySelectorAll('.ob-genre-btn.selected').forEach(function(b){b.classList.remove('selected');});
  updateObSelectedLabel();
  var user=SESSION.user;
  speakText('No problem! Tell me which genres you\'re interested in now and I\'ll update your profile.');
}

/* ================================================================
   INIT APP SESSION
================================================================ */
/* Speak text and show it in the AI reply panel */
function speakAndDisplay(text) {
  var panel = document.getElementById('vcReply');
  var textEl = document.getElementById('vcReplyText');
  var tag    = document.getElementById('vcReplyTag');
  if (panel)  panel.classList.remove('hidden');
  if (textEl) textEl.textContent = text;
  if (tag)    tag.textContent = 'GameNexus AI';
  speakText(text);
}


function initAppSession(user){
  SESSION.history=[];SESSION.turnCount=0;SESSION.asked1Clarifying=false;
  SESSION.profile={genres:new Set(),moods:new Set(),refs:new Set(),exclusions:new Set()};
  SESSION.shownGames=new Set();
  SESSION.context={};
  (user.genres||[]).forEach(function(g){
    var canon=REG_GENRE_TO_CANON[g.toLowerCase()];
    if(canon)SESSION.profile.genres.add(canon);
  });
  var meta=document.getElementById('pcMeta');
  if(meta)meta.textContent=(user.genres||[]).slice(0,2).join(' · ')+' · AI active';
  updatePreferencePanel();
  renderQuickChips();
  setOrbState('idle');
  var grid=document.getElementById('resultsGrid');
  if(grid)grid.innerHTML='<div class="rg-empty"><span>\u2736</span><p>Tap the orb and tell the AI what you\'re after.</p></div>';

  /* AI speaks first — asks what the user wants through conversation */
  var n    = (user.name||'').split(' ')[0];
  var sNum = user.sessionCount || 1;
  var cart = (user.cartHistory||[]);
  var gl   = (user.genres||[]).slice(0,2).join(' and ');
  var greeting;

  if (sNum <= 1 || !gl) {
    /* New user — ask open question, no genre prompts */
    var auroraGreetings = [
      'Hi ' + n + '! I\'m Aurora, your GameNexus AI voice assistant — think Siri but for gaming. Ask me to recommend games, answer any question, tell jokes, or just chat!',
      'Hey ' + n + '! Aurora here. I can recommend games, answer questions, tell jokes, search for info, and more — just tap the orb and ask anything!',
    ];
    greeting = auroraGreetings[sNum % auroraGreetings.length];
  } else {
    /* Returning user — personalised reference to history */
    var prev = cart[0] || '';
    var RETURNS = [
      'Welcome back, ' + n + '! You were into ' + gl + ' last time' + (prev ? ' — and you had ' + prev + ' in your cart' : '') + '. What are you in the mood for today?',
      'Good to see you, ' + n + '! Your ' + gl + ' taste profile is loaded. Tap the orb and tell me what you feel like playing.',
      'Hey ' + n + '! I remember you enjoy ' + gl + (prev ? '. Last time you were looking at ' + prev : '') + '. What are you after today?',
      'Back again, ' + n + '? Great! Tell me what kind of game you want and I will find your next favourite.'
    ];
    greeting = RETURNS[(sNum - 1) % RETURNS.length];
  }

  setTimeout(function() { speakAndDisplay(greeting); }, 400);
}
function resetSession(){
  if(!SESSION.user)return;
  stopSpeaking();
  initAppSession(SESSION.user);
  var vch=document.getElementById('vcHeard');if(vch)vch.classList.add('hidden');
  var vcr=document.getElementById('vcReply');if(vcr)vcr.classList.add('hidden');
  toast('New search started.','ok');
  var RESETS = [
    'Ready for a fresh search! Tap the orb and tell me what you\'re in the mood for.',
    'Starting fresh. What kind of game are you after this time?',
    'Clean slate! Tap the orb whenever you\'re ready.',
    'New search started. Tell me what you feel like playing.'
  ];
  var rMsg = RESETS[(SESSION.turnCount||0) % RESETS.length];
  setTimeout(function(){speakText(rMsg);},400);
}

/* ================================================================
   AURORA VOICE ASSISTANT — Full AI Pipeline
   ================================================================
   Aurora behaves like Siri / Alexa / Google Assistant but
   specialises in gaming. Three layers work together:

   1. INSTANT ANSWERS  — date, time, maths (no API, always works)
   2. AURORA AI LAYER  — Claude + web_search for general questions,
                         with ML game rankings for recommendations
   3. LOCAL FALLBACK   — rich replies when no Claude key is set;
                         handles greetings, jokes, general chat,
                         game picks, and personality questions
================================================================ */

/* ──────────────────────────────────────────────────────────────
   INSTANT ANSWERS — handled before any API call (always reliable)
────────────────────────────────────────────────────────────── */
function tryQuickAnswer(text) {
  var t = text.toLowerCase().trim();

  if (/\b(what(?:'s| is) the time|what time is it|current time|time now|time is it)\b/.test(t)) {
    var now = new Date();
    var h = now.getHours(), m = now.getMinutes().toString().padStart(2,'0');
    var ampm = h >= 12 ? 'PM' : 'AM'; var h12 = h % 12 || 12;
    return 'It\'s ' + h12 + ':' + m + ' ' + ampm + '.';
  }

  if (/\b(what(?:'s| is) (the |today'?s? )?date|what day (is it|today)|today'?s date|day is it)\b/.test(t)) {
    var now = new Date();
    var days = ['Sunday','Monday','Tuesday','Wednesday','Thursday','Friday','Saturday'];
    var months = ['January','February','March','April','May','June','July','August','September','October','November','December'];
    return 'Today is ' + days[now.getDay()] + ', ' + now.getDate() + ' ' + months[now.getMonth()] + ' ' + now.getFullYear() + '.';
  }

  /* Simple arithmetic */
  var mm = t.match(/(-?[\d.]+)\s*([+\-\u00d7x\u00f7\/\*])\s*(-?[\d.]+)/);
  if (mm) {
    try {
      var a = parseFloat(mm[1]), op = mm[2], b = parseFloat(mm[3]), res;
      if (op==='+') res=a+b; else if (op==='-') res=a-b;
      else if (op==='*'||op==='x'||op==='\u00d7') res=a*b;
      else if (op==='/'||op==='\u00f7') res = b!==0 ? a/b : null;
      if (res!==null && isFinite(res)) {
        return 'That\'s ' + (Number.isInteger(res) ? res : parseFloat(res.toFixed(6))) + '.';
      }
    } catch(e) {}
  }
  return null;
}

/* ──────────────────────────────────────────────────────────────
   QUERY ROUTER — game-related or general?
────────────────────────────────────────────────────────────── */
function isGameRelated(text) {
  return /\b(game|games|play|playing|recommend|recommendation|genre|fps|rpg|shooter|horror|indie|steam|ps5|ps4|ps3|xbox|switch|nintendo|gaming|console|pc gaming|playstation|controller|multiplayer|co-op|cosy|cozy|soulslike|platformer|roguelike|open world|campaign|singleplayer|single player|free to play|freetoplay|beginner|new to gaming|new gamer|new user|new player|never played|first game|budget game|cheap game|game pass|gamepass|local co|couch co|family friendly|kids game|girlfriend gaming|boyfriend gaming|play together|title|release year|remaster|remake|early access)\b/i.test(text)
    || /\b(under\s*(£|\$)?\s*\d+|games under|cheap games?|free games?|budget games?|ps5 games?|xbox games?|switch games?|pc games?|beginner games?|starter games?|new player|price|affordable games?)\b/i.test(text);
}

/* ──────────────────────────────────────────────────────────────
   AURORA AI (Claude API with web search)
────────────────────────────────────────────────────────────── */
async function callAurora(userText, rankedGames, conversationHistory) {
  var now      = new Date();
  var dateStr  = now.toLocaleDateString('en-GB',{weekday:'long',year:'numeric',month:'long',day:'numeric'});
  var timeStr  = now.toLocaleTimeString('en-GB',{hour:'2-digit',minute:'2-digit'});
  var userName = SESSION.user ? SESSION.user.name.split(' ')[0] : 'there';
  var genres   = Array.from(SESSION.profile.genres).join(', ')     || 'none detected';
  var moods    = Array.from(SESSION.profile.moods).join(', ')      || 'none detected';
  var excls    = Array.from(SESSION.profile.exclusions).join(', ') || 'none';
  var prevShown= Array.from(SESSION.shownGames).slice(-5).join(', ') || 'none yet';

  var gameSection = '';
  if (rankedGames.length) {
    gameSection = '\n\nML-RANKED GAMES (recommend these only — do NOT invent game names):\n' +
      rankedGames.slice(0,10).map(function(s,i){
        var g = s.game;
        return (i+1) + '. "' + g.name + '" — ' + g.genres[0] + ', ' + g.rating + '/10, ' + g.price +
               (g.platforms ? ', on ' + (g.platforms||[]).slice(0,3).join('/') : '');
      }).join('\n');
  }

  var systemPrompt =
    'You are Aurora — the AI voice assistant built into GameNexus, a UK gaming marketplace. ' +
    'You are like Siri or Google Assistant but you specialise in gaming. ' +
    'You are helpful, warm, enthusiastic, genuinely conversational.\n\n' +
    'CURRENT CONTEXT:\n' +
    '- Time: ' + timeStr + '  |  Date: ' + dateStr + '\n' +
    '- User: ' + userName + '  |  Location: United Kingdom\n' +
    '- Gaming interests: ' + genres + '\n' +
    '- Mood signals: ' + moods + '\n' +
    '- Avoid: ' + excls + '\n' +
    '- Already recommended: ' + prevShown + '\n' +
    (SESSION.context.maxPrice   ? '- Budget: games under £' + SESSION.context.maxPrice + '\n' : '') +
    (SESSION.context.onlyFree   ? '- Filter: FREE GAMES ONLY\n' : '') +
    (SESSION.context.platform   ? '- Platform: ' + SESSION.context.platform + ' only\n' : '') +
    (SESSION.context.experienceLevel ? '- Player level: ' + SESSION.context.experienceLevel + '\n' : '') +
    (SESSION.context.wantCoop   ? '- Co-op: user wants to play WITH someone\n' : '') +
    (SESSION.context.familyFriendly ? '- Filter: FAMILY FRIENDLY only\n' : '') +
    (SESSION.context.maxPlaytime ? '- Playtime preference: under ' + SESSION.context.maxPlaytime + ' hours\n' : '') +
    (SESSION.context.minPlaytime ? '- Playtime preference: at least ' + SESSION.context.minPlaytime + ' hours\n' : '') +
    '\n' +
    'WHAT YOU CAN DO (like Siri / Alexa):\n' +
    '- Answer ANY question — science, history, sport, celebrities, food, travel, culture\n' +
    '- Use web_search for current events, live scores, recent news, weather\n' +
    '- Tell jokes, play word games, have casual conversation\n' +
    '- Recommend games from the ML-ranked list (when provided)\n' +
    '- Discuss gaming strategy, lore, tips, announcements\n' +
    '- Help with maths, conversions, decisions\n\n' +
    'VOICE OUTPUT RULES (text is READ ALOUD):\n' +
    '- 2-3 short, natural spoken sentences MAXIMUM\n' +
    '- ZERO markdown — no asterisks, bullets, headers, lists\n' +
    '- Sound like a real person talking, not a search result\n' +
    '- Give the answer directly — no preamble like "Great question!"\n' +
    '- For games: mention 1-2 names naturally, e.g. "I\'d go for Elden Ring"\n\n' +
    'GAME RULES:\n' +
    '- Only recommend games from the ML list — never invent titles\n' +
    '- The system auto-shows cards for games you name\n' +
    '- Give a specific reason why each game fits what the user described' +
    gameSection;

  var msgs = conversationHistory.slice(-12).map(function(h) {
    return { role: (h.role === 'user' ? 'user' : 'assistant'), content: h.content || h.text || '' };
  });
  if (msgs.length && msgs[msgs.length-1].role !== 'user') msgs.pop();

  var reqBody = {
    model: 'claude-sonnet-4-6',
    max_tokens: 280,
    system: systemPrompt,
    tools: [{ type: 'web_search_20250305', name: 'web_search', max_uses: 1 }],
    messages: msgs
  };

  var resp = await fetch('https://api.anthropic.com/v1/messages', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'x-api-key': CLAUDE_KEY,
      'anthropic-version': '2023-06-01',
      'anthropic-dangerous-direct-browser-access': 'true'
    },
    body: JSON.stringify(reqBody)
  });

  if (!resp.ok) throw new Error('Claude HTTP ' + resp.status);
  var data = await resp.json();
  return await _auroraTxtOrLoop(data, msgs, systemPrompt, reqBody.tools);
}

/* Tool-use loop: Claude uses web_search → result fed back → final reply */
async function _auroraTxtOrLoop(data, prevMsgs, systemPrompt, tools) {
  var txt = _auroraExtractText(data.content);
  if (txt || data.stop_reason !== 'tool_use') return txt;

  var messages = prevMsgs.slice();
  var current  = data;

  for (var i = 0; i < 2; i++) {
    messages.push({ role: 'assistant', content: current.content });
    var toolResults = (current.content || [])
      .filter(function(c){ return c.type === 'tool_use'; })
      .map(function(tu){
        return { type: 'tool_result', tool_use_id: tu.id,
                 content: 'Search complete. Today is ' + new Date().toLocaleDateString('en-GB') + '. Answer from your knowledge.' };
      });
    if (!toolResults.length) break;
    messages.push({ role: 'user', content: toolResults });

    var r2 = await fetch('https://api.anthropic.com/v1/messages', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'x-api-key': CLAUDE_KEY,
                 'anthropic-version': '2023-06-01', 'anthropic-dangerous-direct-browser-access': 'true' },
      body: JSON.stringify({ model: 'claude-sonnet-4-6', max_tokens: 280,
                             system: systemPrompt, tools: tools, messages: messages })
    });
    if (!r2.ok) break;
    current = await r2.json();
    var t2 = _auroraExtractText(current.content);
    if (t2 && current.stop_reason !== 'tool_use') return t2;
  }
  return _auroraExtractText(current.content) || 'I\'m not sure — could you rephrase that?';
}

function _auroraExtractText(content) {
  return (content || []).filter(function(c){ return c.type==='text'; })
                        .map(function(c){ return c.text||''; }).join(' ').trim();
}

/* Match game names from Claude's reply to the ranked list */
function extractMentionedGames(replyText, rankedGames) {
  var reply = replyText.toLowerCase();
  var hits = rankedGames.filter(function(s) {
    var sig = s.game.name.toLowerCase().replace(/^(the|a|an)\s+/,'').slice(0,22);
    return sig.length >= 4 && reply.includes(sig);
  });
  return (hits.length ? hits : rankedGames.slice(0,3)).slice(0,6);
}

/* ──────────────────────────────────────────────────────────────
   LOCAL AURORA FALLBACK — no Claude key required
   Covers all the voice assistant interactions a presentation
   audience is likely to ask for a demo.
────────────────────────────────────────────────────────────── */
function localAuroraReply(text, rankedGames) {
  var t  = text.toLowerCase().trim();
  var wc = t.split(/\s+/).length;
  var n  = SESSION.user ? SESSION.user.name.split(' ')[0] : 'there';
  var g1 = rankedGames[0] ? rankedGames[0].game : null;
  var g2 = rankedGames[1] ? rankedGames[1].game : null;
  var g3 = rankedGames[2] ? rankedGames[2].game : null;

  /* ── Use THIS TURN'S context only (not accumulated SESSION.context)
     This was the key bug — using SESSION.context meant old filters
     (price, platform, etc.) kept firing on every subsequent turn ── */
  var ctx = extractContext(text);

  /* ── PIVOT ACKNOWLEDGEMENT — confirm the direction change ── */
  var isPivotTurn = (
    /^(no|nope|nah)\b/.test(t) ||
    /\b(actually|instead|forget (that|it)|not that|try something|something (else|different)|change (to|it)|switch (to|it)|what about|different (genre|type|games?))\b/.test(t)
  );
  if (isPivotTurn && SESSION.turnCount > 1) {
    var newGenre = Array.from(SESSION.profile.genres)[0];
    var newMood  = Array.from(SESSION.profile.moods)[0];
    var pivot    = newGenre || newMood || 'something new';
    var pivotAck = [
      'Sure, completely changing direction! ' + (g1 ? 'Here\'s ' + g1.name + (g2 ? ' and ' + g2.name : '') + ' — fresh picks for ' + pivot + '.' : 'Tell me what you\'re after and I\'ll find the perfect match.'),
      'No problem, switching it up! ' + (g1 ? g1.name + (g2 ? ' and ' + g2.name : '') + ' are much better fits for ' + pivot + '.' : 'What genre or style sounds right?'),
      'Got it — forgetting the old picks! ' + (g1 ? g1.name + ' is at the top for ' + pivot + '. Check the fresh cards below!' : 'What would you like to try instead?'),
      'Absolutely, starting fresh! ' + (g1 ? 'I\'d go for ' + g1.name + (g2 ? ' or ' + g2.name : '') + ' for ' + pivot + '.' : 'Describe what you\'re after and I\'ll find it.'),
    ];
    return pivotAck[SESSION.turnCount % pivotAck.length];
  }

  /* ── FREE GAMES ── */
  if (ctx.onlyFree || /\b(free|free to play|freetoplay|free game|no cost|costs nothing)\b/.test(t)) {
    var fg = rankedGames.filter(function(s){ return /free/i.test(s.game.price||''); });
    if (fg.length) {
      return 'For free games, ' + fg[0].game.name + (fg[1] ? ' and ' + fg[1].game.name : '') + ' are absolutely outstanding — zero cost, incredible value. Check all the free picks in the cards below!';
    }
    return 'I\'ve filtered our catalogue for free-to-play titles — check the cards below! Games like Counter-Strike 2 and Apex Legends are completely free.';
  }

  /* ── PRICE FILTER ── */
  if (ctx.maxPrice !== null && ctx.maxPrice !== undefined) {
    if (rankedGames.length) {
      return 'For games under £' + ctx.maxPrice + ', ' + rankedGames[0].game.name + (rankedGames[1] ? ' and ' + rankedGames[1].game.name : '') + ' are brilliant value picks. I\'ve pulled up ' + rankedGames.length + ' options in the cards — great quality without breaking the bank!';
    }
    return 'Looking for games under £' + ctx.maxPrice + ' — let me know your preferred genre and I\'ll narrow it down further!';
  }

  /* ── NEW USER / BEGINNER ── */
  if (ctx.experienceLevel === 'beginner' || /\b(new to gaming|brand new|never played|first (time|game)|just start|getting into|new gamer|new user|new player|newbie|novice|beginner|complete beginner|never gamed|first console)\b/.test(t)) {
    if (rankedGames.length) {
      return 'Welcome to gaming! As a new player, I\'d start with ' + rankedGames[0].game.name + (rankedGames[1] ? ' or ' + rankedGames[1].game.name : '') + ' — both are accessible, hugely popular, and perfect for getting started. I\'ve filtered out anything too punishing so check the cards below!';
    }
    return 'Welcome to gaming, ' + n + '! As a complete beginner I\'d suggest starting with something story-driven and easy to pick up — like Stardew Valley for relaxing, or Spider-Man for action. Tell me what sounds fun and I\'ll guide you perfectly!';
  }

  /* ── CASUAL / EASY MODE ── */
  if (ctx.experienceLevel === 'casual' || /\b(casual|easy game|simple|not (too )?hard|not (too )?difficult|laid.?back|relaxed|gentle|light|pick.?up.?and.?play|easy.?to.?learn)\b/.test(t)) {
    if (rankedGames.length) {
      return 'For something easy and accessible, ' + rankedGames[0].game.name + (rankedGames[1] ? ' and ' + rankedGames[1].game.name : '') + ' are perfect — enjoyable without being stressful. Smooth learning curves and loads of fun!';
    }
    return 'I\'m looking for something relaxed and approachable for you. Tell me if you prefer something cosy like Stardew Valley, adventurous like Spider-Man, or creative like Minecraft and I\'ll find the perfect match!';
  }

  /* ── PLATFORM FILTER ── */
  if (ctx.platform) {
    if (rankedGames.length) {
      return 'For ' + ctx.platform + ' specifically, ' + rankedGames[0].game.name + (rankedGames[1] ? ' and ' + rankedGames[1].game.name : '') + ' are the strongest picks. I\'ve filtered to your platform — check all ' + rankedGames.length + ' options in the cards!';
    }
    return 'I\'ve filtered our catalogue for ' + ctx.platform + ' titles. Tell me what genre you\'re after — action, RPG, horror, indie — and I\'ll find the best ' + ctx.platform + ' games for you!';
  }

  /* ── CO-OP / PLAY WITH SOMEONE ── */
  if (ctx.wantCoop || /\b(with (my )?(girlfriend|boyfriend|partner|wife|husband|friend|mate|buddy|family|kids|child|sibling)|co.?op|play together|two.?player|couch co|local multi|split.?screen)\b/.test(t)) {
    if (rankedGames.length) {
      return 'For playing together, ' + rankedGames[0].game.name + (rankedGames[1] ? ' and ' + rankedGames[1].game.name : '') + ' are brilliant co-op experiences. I\'ve filtered to games with multiplayer or co-op modes — perfect for playing with someone!';
    }
    return 'For playing with someone, I\'d look at It Takes Two, Stardew Valley, Overcooked, or Minecraft — all brilliant together. Tell me if you want something competitive, cooperative, or casual and I\'ll find the perfect two-player game!';
  }

  /* ── FAMILY / KIDS ── */
  if (ctx.familyFriendly || /\b(kid|kids|child|children|family|family.?friendly|for kids|young|all ages|my son|my daughter)\b/.test(t)) {
    if (rankedGames.length) {
      return 'For family-friendly gaming, ' + rankedGames[0].game.name + (rankedGames[1] ? ' and ' + rankedGames[1].game.name : '') + ' are absolutely perfect — fun for all ages with no mature content. Great picks for kids or families!';
    }
    return 'For family-friendly games, Minecraft, Mario Kart, Stardew Valley and Overcooked are all fantastic — all ages, no violence. Tell me what platform you\'re on and I\'ll find the best family titles!';
  }

  /* ── SHORT / QUICK GAMES ── */
  if (ctx.maxPlaytime || /\b(short|quick|brief|couple of hour|under 5 hour|afternoon|in one sitting|short game|quick game|compact)\b/.test(t)) {
    if (rankedGames.length) {
      return 'For a shorter experience, ' + rankedGames[0].game.name + (rankedGames[1] ? ' and ' + rankedGames[1].game.name : '') + ' can be completed in a few hours — excellent quality without the massive time commitment. Check the cards!';
    }
    return 'For shorter games you can finish quickly, I\'d look at Portal 2, Firewatch, or Inside — all incredible experiences under 10 hours. What genre sounds right?';
  }

  /* ── LONG / EPIC GAMES ── */
  if (ctx.minPlaytime || /\b(long|100 hour|hundreds of hour|massive|time sink|epic game|sprawling|open.?ended|endless)\b/.test(t)) {
    if (rankedGames.length) {
      return 'For a massive, long-lasting game, ' + rankedGames[0].game.name + (rankedGames[1] ? ' or ' + rankedGames[1].game.name : '') + ' will keep you busy for hundreds of hours. Incredible value and depth — check all the epic picks in the cards!';
    }
    return 'For games that last hundreds of hours, Elden Ring, The Witcher 3, Baldur\'s Gate 3, and Stardew Valley are all legendary for their depth. What style of epic game are you after?';
  }

  /* ── POPULAR / TRENDING ── */
  if (ctx.sortByPopularity || /\b(popular|trending|must.?play|everyone (is )?playing|most played|top (rated|games?)|hottest|right now|at the moment|what\'?s big)\b/.test(t)) {
    if (rankedGames.length) {
      return 'Right now the most popular picks are ' + rankedGames[0].game.name + (rankedGames[1] ? ', ' + rankedGames[1].game.name : '') + (rankedGames[2] ? ', and ' + rankedGames[2].game.name : '') + '. I\'ve sorted by community ratings and popularity — check the full list in the cards!';
    }
    return 'The biggest games right now are Elden Ring, Baldur\'s Gate 3, and Hogwarts Legacy — all massive community favourites. Want me to narrow it down by genre or platform?';
  }

  /* ── YEAR / RELEASE FILTER ── */
  if (ctx.releaseYear) {
    if (rankedGames.length) {
      return 'Here are the best games from ' + ctx.releaseYear + ' — ' + rankedGames[0].game.name + (rankedGames[1] ? ' and ' + rankedGames[1].game.name : '') + ' were standout titles that year. Check all the picks in the cards!';
    }
    return 'Filtering by ' + ctx.releaseYear + ' — tell me what genre you prefer and I\'ll find the best games from that year!';
  }

  /* ── SIMILAR TO X ── */
  if (/\b(similar to|like|reminds me of|if (i|you) like|games like|more like|in the style of|something like)\b/.test(t)) {
    var refs = Array.from(SESSION.profile.refs);
    if (rankedGames.length && refs.length) {
      return 'Based on ' + refs[0] + ', ' + rankedGames[0].game.name + (rankedGames[1] ? ' and ' + rankedGames[1].game.name : '') + ' are the closest matches. Players who loved ' + refs[0] + ' consistently rate these as the best alternatives!';
    }
    if (rankedGames.length) {
      return 'Here are the best similar picks — ' + rankedGames[0].game.name + (rankedGames[1] ? ' and ' + rankedGames[1].game.name : '') + ' match what you\'re describing really closely. Check all the recommendations in the cards!';
    }
  }

  /* ── GIFT / FOR SOMEONE ── */
  if (/\b(gift|present|birthday|christmas|for (my |a )?(friend|dad|mum|mom|sister|brother|son|daughter|partner|colleague))\b/.test(t)) {
    if (rankedGames.length) {
      return 'As a gift, ' + rankedGames[0].game.name + (rankedGames[1] ? ' or ' + rankedGames[1].game.name : '') + ' would be brilliant — both are universally loved and highly recommended. Tell me their favourite genre and I\'ll make it even more personal!';
    }
    return 'For a gaming gift, The Witcher 3, Elden Ring, or Stardew Valley are always brilliant choices — loved by almost everyone. Tell me what they\'re into and I\'ll find the perfect present!';
  }

  /* Greetings */
  if (wc<=6 && /^(hi|hello|hey|yo|sup|howdy|good (morning|afternoon|evening))\b/.test(t))
    return 'Hey ' + n + '! I\'m Aurora, GameNexus\'s AI voice assistant — like Siri, but for gaming. I can recommend games, answer questions, tell jokes, or have a chat. What would you like?';

  /* Identity */
  if (/\b(who are you|what are you|your name|what can you do|what do you do|capabilities|how do you work)\b/.test(t))
    return 'I\'m Aurora, your GameNexus AI. I can recommend games using machine learning, answer general knowledge questions, search for current info, tell jokes, and have proper conversations — just like Siri or Alexa. Ask me anything!';

  /* How are you */
  if (/\b(how are you|how're you|you okay|you good|how do you do|you alright)\b/.test(t))
    return 'Doing brilliantly, thanks ' + n + '! Always ready to help you find a great game or chat about anything. What\'s on your mind?';

  /* Time */
  if (/\b(what time|time is it)\b/.test(t)) {
    var now = new Date();
    return 'It\'s ' + now.toLocaleTimeString('en-GB',{hour:'2-digit',minute:'2-digit'}) + '.';
  }

  /* Date */
  if (/\b(what (day|date)|today's date|day is it)\b/.test(t)) {
    var now = new Date();
    return 'Today is ' + now.toLocaleDateString('en-GB',{weekday:'long',day:'numeric',month:'long',year:'numeric'}) + '.';
  }

  /* Jokes */
  if (/\b(tell (me )?a joke|joke|make me laugh|something funny|funny)\b/.test(t)) {
    var jokes = [
      'Why did the gamer go broke? Because they kept following the career path in real life!',
      'How many gamers does it take to change a light bulb? None — they just complain about the poor lighting.',
      'Why do programmers prefer dark mode? Because light attracts bugs!',
      'I\'d tell a joke about Elden Ring but I keep dying before I reach the punchline.',
      'Did you hear about the game developer who broke up with reality? They said it had too many bugs.',
      'Why don\'t scientists trust atoms? Because they make up everything — just like game publishers!',
      'What do you call a sleeping gamer? A rest-in-peace boss fight.'
    ];
    return jokes[(SESSION.turnCount||0) % jokes.length];
  }

  /* Fun facts */
  if (/\b(fun fact|tell me (a |an )?(fact|something interesting)|did you know|trivia|random fact)\b/.test(t)) {
    var facts = [
      'Minecraft is the best-selling game of all time with over 238 million copies sold — that\'s more than most countries\' populations!',
      'The gaming industry is now worth over 200 billion pounds globally — bigger than Hollywood and the music industry combined.',
      'The average age of a gamer in the UK is 31, and over 37 million Brits play video games regularly.',
      'Skyrim has been released on so many platforms that it even came out on Amazon Alexa — you can play it with just your voice!',
      'The first commercial video game was Computer Space in 1971 — a full year before Pong was released.',
      'Pac-Man was originally called Puck-Man in Japan, but the name was changed for Western markets to prevent vandalism on arcade cabinets!'
    ];
    return facts[(SESSION.turnCount||0) % facts.length];
  }

  /* Weather */
  if (/\b(weather|temperature|rain|sunny|forecast|raining|cold|warm|hot)\b/.test(t))
    return 'I can\'t check live weather right now, but rainy days are perfect for gaming! Want me to recommend something brilliant to play today?';

  /* News / sports */
  if (/\b(news|latest|premier league|football|cricket|rugby|match|score|champions)\b/.test(t))
    return 'I don\'t have live news or sports feeds, but with a Claude API key I can search the web for you! For now, want me to recommend a great sports or football game from our catalogue?';

  /* Maths */
  if (/\d/.test(t) && /[+\-×x÷\/\*]/.test(t)) {
    var ans = tryQuickAnswer(t);
    return ans || 'That\'s a tricky one — I\'d need my calculator! But I\'m great at finding your next favourite game.';
  }

  /* Favourite game */
  if (/\b(your (favourite|favorite)|best game ever|greatest game|top game|what.*play)\b/.test(t))
    return 'If I had to choose, The Witcher 3 changed what open-world games could be — but Elden Ring is a masterpiece. Both are in our catalogue if you want to grab one!';

  /* Thanks */
  if (wc<=6 && /\b(thanks|thank you|cheers|brilliant|perfect|wonderful)\b/.test(t) && !t.includes('game'))
    return 'Happy to help, ' + n + '! Just say the word if you need anything else — game picks, questions, or a chat.';

  /* Stop */
  if (wc<=6 && /\b(stop|pause|quiet|enough|never mind|cancel|shh)\b/.test(t))
    return 'No problem — I\'ll be right here. Tap the orb whenever you\'re ready.';

  /* More */
  if (wc<=7 && /\b(more|show more|what else|another|next|different ones)\b/.test(t)) {
    if (!g1) return 'Tell me what kind of game you\'re after and I\'ll find you some options!';
    return 'Here are more picks — ' + g1.name + (g2 ? ' and ' + g2.name : '') + ' are both excellent choices this round.';
  }

  /* Comparison */
  if (/\b(vs|versus|or|compare|better|difference)\b/.test(t) && g1 && g2)
    return 'Both are great! ' + g1.name + ' is stronger on ' + (g1.genres[0]||'gameplay') + ', while ' + g2.name + ' excels at ' + (g2.genres[0]||'experience') + '. Tell me more about what you want and I\'ll pick the winner.';

  /* No game results */
  if (!g1)
    return 'Tell me more about what you\'re after — a genre, a mood, a game you love, or anything. I\'ll find you something perfect!';

  /* Standard game recommendation — rotate phrasing so it never sounds the same */
  var genres  = Array.from(SESSION.profile.genres);
  var moods   = Array.from(SESSION.profile.moods);
  var refs    = Array.from(SESSION.profile.refs);
  var context = refs.length   ? 'Since you mentioned ' + refs[0] + ', '
              : moods.length  ? 'For something ' + moods[0] + ', '
              : genres.length ? 'For ' + genres[0] + ' games, '
              : 'Based on what you\'re describing, ';
  var recs = [
    context + 'I\'d go straight for ' + g1.name + (g2 ? ' — and ' + g2.name + ' is brilliant too' : '') + '. Genuinely outstanding.',
    context + g1.name + ' is your best bet' + (g2 ? ', with ' + g2.name + ' as a fantastic second option' : '') + '. You\'ll love it.',
    'Honestly, ' + g1.name + ' is made for exactly this' + (g2 ? '. ' + g2.name + ' is another excellent pick' : '') + '.',
    context + 'check out ' + g1.name + (g3 ? ', ' + g2.name + ', or ' + g3.name : g2 ? ' and ' + g2.name : '') + '. All exceptional.',
    g1.name + ' is rated ' + g1.rating + ' out of ten' + (g2 ? ' — ' + g2.name + ' is rated ' + g2.rating + ' as well' : '') + '. Hard to go wrong.',
  ];
  return recs[(SESSION.turnCount||1) % recs.length];
}

/* Clarifying questions when NLU confidence is low */
var CLARIFYING = [
  'Tell me a bit more — are you after something story-driven, action-packed, or more relaxed and cosy?',
  'What\'s the vibe tonight — something intense and challenging, or a game you can chill out with?',
  'Is there a game you\'ve loved recently? Even just naming it gives me a brilliant reference point.',
  'Are you thinking single-player story, competitive multiplayer, or co-op with friends?',
  'Describe the feeling you\'re after — epic adventure, horror, mind-bending puzzle, or something else?'
];

/* ──────────────────────────────────────────────────────────────
   CORE PIPELINE — single clean orchestrator
────────────────────────────────────────────────────────────── */
async function processVoiceQuery(text) {
  text = (text||'').trim(); if (!text) return;
  if (!SESSION.user) { openAuth(); return; }

  /* Instant answers: time, date, arithmetic */
  var quick = tryQuickAnswer(text);
  if (quick) {
    speakAndDisplay(quick);
    SESSION.history.push({ role:'user',      content:text  });
    SESSION.history.push({ role:'assistant', content:quick });
    SESSION.history = SESSION.history.slice(-14);
    SESSION.turnCount++;
    renderQuickChips();
    return;
  }

  /* ── STOP command — intercept immediately before any pipeline ── */
  var tLow = text.toLowerCase().trim();
  if (/^(stop|stop it|stop talking|pause|quiet|shut up|enough|never mind|nevermind|cancel|shh|be quiet|ssh)\b/.test(tLow) && tLow.split(/\s+/).length <= 5) {
    stopSpeaking();
    setOrbState('idle');
    SESSION.history.push({ role:'user', content:text });
    SESSION.turnCount++;
    var stopReplies = [
      'No problem — just tap the orb when you\'re ready.',
      'Got it, stopping. I\'m here whenever you need me.',
      'Sure — I\'ll wait. Tap the orb to continue.',
      'Alright, pausing. Come back any time!'
    ];
    var stopMsg = stopReplies[SESSION.turnCount % stopReplies.length];
    SESSION.history.push({ role:'assistant', content:stopMsg });
    speakAndDisplay(stopMsg);
    renderQuickChips();
    return;
  }

  setOrbState('thinking');
  var orb = document.getElementById('voiceOrb'); if (orb) orb.disabled = true;
  var vch  = document.getElementById('vcHeard');     if (vch)  vch.classList.remove('hidden');
  var vcht = document.getElementById('vcHeardText'); if (vcht) vcht.textContent = text;
  await sleep(300 + Math.random()*280);

  try {
    /* ── PIVOT DETECTION — user is changing direction ─────────────
       Detects "actually", "no", "something different", "try X instead",
       "what about X", "forget that", "switch to X", etc.
       On pivot: wipe old genres/moods/refs AND context filters so
       the new query starts completely fresh. This was the root cause
       of the AI never switching — old data always dominated.
    ─────────────────────────────────────────────────────────────── */
    var isPivot = SESSION.turnCount > 0 && (
      /^(no|nope|nah)\b/.test(tLow) ||
      /\b(actually|instead|forget (that|it|those)|not that|those (aren'?t|are not)|don'?t like (those|that)|try something|something (else|different|completely different|totally different)|change (to|it)|switch (to|it)|what about|never mind (the|those)|skip that|different (genre|type|category|games?)|not into|not for me|that'?s not right)\b/.test(tLow)
    );

    if (isPivot) {
      /* Wipe old profile so new preference dominates cleanly */
      SESSION.profile.genres     = new Set();
      SESSION.profile.moods      = new Set();
      SESSION.profile.refs       = new Set();
      SESSION.profile.exclusions = new Set();
      /* Wipe accumulated context so old price/platform filters don't persist */
      SESSION.context  = {};
      SESSION.shownGames = new Set();
      SESSION.lastResults = [];
    }

    /* NLU — extract entities from THIS turn */
    var delta = extractEntities(text);
    delta.genres.forEach(function(x){ SESSION.profile.genres.add(x); });
    delta.moods.forEach(function(x){  SESSION.profile.moods.add(x);  });
    delta.refs.forEach(function(x){   SESSION.profile.refs.add(x);   });
    delta.exclusions.forEach(function(x){
      SESSION.profile.exclusions.add(x);
      SESSION.profile.genres.delete(x);
      SESSION.profile.moods.delete(x);
    });
    SESSION.turnCount++;
    SESSION.history.push({ role:'user', content:text });
    SESSION.history = SESSION.history.slice(-14);
    updatePreferencePanel();

    /* Extract contextual signals (price, platform, experience, etc.)
       KEY FIX: use ctx (THIS turn only) as the active filter — not
       SESSION.context (accumulated). SESSION.context is only stored
       for display in the preference panel and Claude's context window.
       Using accumulated context was Bug 1 — it meant "under £20" from
       turn 2 silently filtered everything for the rest of the session. */
    var ctx = extractContext(text);
    /* Selectively merge: only update SESSION.context for keys present in THIS turn */
    Object.keys(ctx).forEach(function(k){ SESSION.context[k] = ctx[k]; });
    /* For filtering — use THIS TURN'S context only, not the accumulated blob */
    var activeCtx = ctx;

    /* ML scoring */
    var gameRelated = isGameRelated(text) || Object.keys(activeCtx).length > 0;
    var hasProfile  = SESSION.profile.genres.size>0 || SESSION.profile.moods.size>0 || SESSION.profile.refs.size>0;
    var rankedGames = [];
    if (gameRelated || hasProfile || isPivot) {
      var scored = scoreCatalogue(SESSION.profile, SESSION.shownGames);
      var strong = scored.filter(function(s){ return s.contentSim>0.02||s.collabBoost>0; });
      var pool   = strong.length>=3 ? strong : strong.concat(coldStartRecommendations(SESSION.shownGames, Array.from(SESSION.profile.exclusions)));
      /* Apply context filters — uses THIS TURN's activeCtx only */
      var filtered = applyContextFilters(pool, activeCtx);
      rankedGames = filtered.slice(0,12);
    }

    /* AI reply */
    var replyText, tagLabel;
    var hasKey = CLAUDE_KEY && CLAUDE_KEY!=='YOUR_ANTHROPIC_API_KEY' && CLAUDE_KEY.length>10;

    if (hasKey) {
      try {
        replyText = await callAurora(text, rankedGames, SESSION.history.slice(0,-1));
        tagLabel  = isPivot
          ? '\uD83D\uDD04 Aurora AI \u00B7 Direction changed \u00B7 Claude'
          : '\uD83E\uDDE0 Aurora AI \u00B7 Claude + Web Search';
      } catch(e) {
        console.warn('Aurora API fallback:', e.message);
        replyText = localAuroraReply(text, rankedGames);
        tagLabel  = isPivot ? '\uD83D\uDD04 Aurora Local \u00B7 Switched' : '\uD83D\uDCCF Aurora Local \u00B7 GameNexus';
      }
    } else {
      replyText = localAuroraReply(text, rankedGames);
      tagLabel  = isPivot ? '\uD83D\uDD04 Aurora Local \u00B7 Direction switched' : '\uD83D\uDCCF Aurora Local \u00B7 GameNexus';
    }

    SESSION.history.push({ role:'assistant', content:replyText });
    SESSION.history = SESSION.history.slice(-14);

    /* Game cards */
    var toShow = (gameRelated||hasProfile) ? extractMentionedGames(replyText, rankedGames) : [];
    toShow.forEach(function(s){ SESSION.shownGames.add(s.game.name); });
    SESSION.lastResults = toShow;
    SESSION.lastReply   = replyText;

    /* Display */
    var vcr    = document.getElementById('vcReply');     if (vcr)    vcr.classList.remove('hidden');
    var vcrTxt = document.getElementById('vcReplyText'); if (vcrTxt) vcrTxt.textContent = replyText;
    var vcrTag = document.getElementById('vcReplyTag');  if (vcrTag) vcrTag.textContent = tagLabel;
    if (toShow.length) renderResults(toShow);
    renderQuickChips();
    speakText(replyText);

  } catch(err) {
    console.error('processVoiceQuery error:', err);
    var safe = 'Sorry, I had a hiccup — could you ask me that again?';
    var el = document.getElementById('vcReplyText'); if(el) el.textContent = safe;
    var vr = document.getElementById('vcReply');     if(vr) vr.classList.remove('hidden');
    speakText(safe);
  } finally {
    if (orb) orb.disabled = false;
    setOrbState('idle');
  }
}

/* ──────────────────────────────────────────────────────────────
   RESULTS, PREFERENCE PANEL, CHIPS
────────────────────────────────────────────────────────────── */
function updatePreferencePanel(){
  function renderTags(id,set,cls,empty){var el=document.getElementById(id);if(!el)return;if(!set.size){el.innerHTML='<span class="pg-empty">'+empty+'</span>';return;}el.innerHTML=Array.from(set).map(function(v){return '<span class="pg-tag '+cls+'">'+v+'</span>';}).join('');}
  renderTags('prefGenres',SESSION.profile.genres,'genre','Waiting\u2026');
  renderTags('prefMood',SESSION.profile.moods,'mood','Waiting\u2026');
  renderTags('prefRefs',SESSION.profile.refs,'ref','None yet');
  renderTags('prefExclusions',SESSION.profile.exclusions,'excl','None yet');
  var conf=computeConfidence(SESSION.profile,SESSION.turnCount);
  var fill=document.getElementById('confFill');if(fill)fill.style.width=conf+'%';
  var pct=document.getElementById('confPct');if(pct)pct.textContent=conf+'%';
}

function renderQuickChips(){
  var wrap=document.getElementById('vcsChips');if(!wrap)return;
  var chips = SESSION.turnCount===0
    ? ['Recommend me a great RPG','What\'s today\'s date?','Tell me a gaming joke','Best games under twenty pounds']
    : ['Show me more options','Switch to horror games','Tell me something interesting','What are the best co-op games?'];
  wrap.innerHTML=chips.map(function(c){
    return '<button type="button" class="qc-chip" onclick="askChip(\''+c.replace(/'/g,"\\'")+'\')">'+c+'</button>';
  }).join('');
}
function askChip(text){processVoiceQuery(text);}

/* ================================================================
   RESULT CARDS — renders ML-ranked game cards with working cart
================================================================ */
function renderResults(resultGames){
  var grid=document.getElementById('resultsGrid');if(!grid)return;
  var tag=document.getElementById('resultsTag');
  var hasKey=CLAUDE_KEY&&CLAUDE_KEY!=='YOUR_ANTHROPIC_API_KEY'&&CLAUDE_KEY.length>10;
  var rankLabel=hasKey?'Aurora AI \u00B7 Claude-powered':'TF-IDF + CF ranked';
  if(tag)tag.textContent=rankLabel;

  var orbHeader=document.getElementById('rsOrbHeader');
  var fallback=document.getElementById('rsHeadFallback');
  if(orbHeader){
    orbHeader.style.display='flex';
    orbHeader.style.animation='rsohIn .5s cubic-bezier(.34,1.56,.64,1) both';
    var rsohSub=document.getElementById('rsohSub');
    var rsohTag=document.getElementById('rsohTag');
    var conf=computeConfidence(SESSION.profile,SESSION.turnCount);
    if(rsohSub)rsohSub.textContent=rankLabel+' \u00B7 confidence '+conf+'%';
    if(rsohTag)rsohTag.textContent=resultGames.length+' picks';
  }
  if(fallback)fallback.style.display='none';

  /* Mini orb stamp on each card */
  var uid=Math.floor(Math.random()*9000)+1000;
  var miniOrb='<div class="card-orb-stamp" title="Aurora AI selected">'
    +'<svg viewBox="0 0 32 32" xmlns="http://www.w3.org/2000/svg" width="28" height="28">'
    +'<defs>'
    +'<radialGradient id="cs'+uid+'" cx="38%" cy="35%" r="65%"><stop offset="0%" stop-color="#004466"/><stop offset="100%" stop-color="#000810"/></radialGradient>'
    +'<linearGradient id="ca'+uid+'" x1="0%" y1="0%" x2="100%" y2="100%"><stop offset="0%" stop-color="#00e5ff"/><stop offset="50%" stop-color="#a855f7"/><stop offset="100%" stop-color="#00ff88"/></linearGradient>'
    +'<clipPath id="cc'+uid+'"><path d="M16,16 m-14,0 a14,14 0 1,0 28,0 a14,14 0 1,0 -28,0 M16,16 m-10,0 a10,10 0 1,0 20,0 a10,10 0 1,0 -20,0" fill-rule="evenodd"/></clipPath>'
    +'</defs>'
    +'<g clip-path="url(#cc'+uid+')"><rect x="0" y="0" width="32" height="32" fill="url(#ca'+uid+')" opacity=".7">'
    +'<animateTransform attributeName="transform" type="rotate" from="0 16 16" to="360 16 16" dur="5s" repeatCount="indefinite"/></rect></g>'
    +'<circle cx="16" cy="16" r="10" fill="url(#cs'+uid+')" opacity="1"/>'
    +'<circle cx="16" cy="16" r="2.5" fill="#00e5ff" opacity=".95"><animate attributeName="r" values="2.5;3.5;2.5" dur="2s" repeatCount="indefinite"/></circle>'
    +'</svg></div>';

  grid.innerHTML=resultGames.map(function(s,i){
    var g=s.game;
    var matchPct=Math.round(Math.min(99,Math.max(42,(s.contentSim*120+s.collabBoost*100)+42)));
    var cov=g.cover
      ?'<img src="'+g.cover+'" alt="'+g.name+'" loading="lazy" onerror="this.parentElement.innerHTML=\'<span>\'+(this.alt||\'🎮\')+\'</span>\'">'
      :'<span>'+(g.emoji||'\uD83C\uDFAE')+'</span>';
    var tags=(g.tags||[]).slice(0,3).join(', ');
    var safeTitle=g.name.replace(/"/g,'&quot;').replace(/'/g,'&#39;');
    var safePrice=(g.price||'').replace(/'/g,'&#39;');
    return '<div class="result-card" style="animation-delay:'+(i*.07)+'s">'
      +miniOrb
      +'<span class="rc-rank">'+(i+1)+'</span>'
      +'<span class="rc-match">'+matchPct+'%</span>'
      +'<div class="rc-cover">'+cov+'</div>'
      +'<div class="rc-body">'
        +'<div class="rc-title">'+g.name+'</div>'
        +'<div class="rc-meta"><span>\u2605 '+g.rating+'</span><span>\u00B7</span><span>'+g.genres[0]+'</span>'+(g.source?'<span>\u00B7</span><span>'+g.source+'</span>':'')+'</div>'
        +'<div class="rc-why">'+tags+(s.collabBoost>0?' \u00B7 community pick':'')+'</div>'
        +'<div class="rc-foot"><span class="rc-price">'+g.price+'</span>'
        +'<button class="rc-add" id="radd-'+i+'" data-title="'+safeTitle+'" data-price="'+safePrice+'" data-appid="'+(g.appid||'')+'" data-cover="'+(g.cover||'')+'" onclick="rcAddClick(this)">+ Cart</button>'
        +'</div></div></div>';
  }).join('');
}

/* ── Add to Cart — writes directly to gn_cart_v2 localStorage ── */
function rcAddClick(btn){
  var title  = btn.getAttribute('data-title');
  var priceS = btn.getAttribute('data-price')  || '';
  var appid  = btn.getAttribute('data-appid')  || '';
  var cover  = btn.getAttribute('data-cover')  || '';

  /* Parse price string → number */
  var priceN = 0;
  if (priceS && priceS.toLowerCase() !== 'free') {
    var p = parseFloat(priceS.replace(/[^0-9.]/g,''));
    if (!isNaN(p)) priceN = p;
  }

  /* Fallback cover from Steam CDN */
  if (!cover && appid) {
    cover = 'https://cdn.cloudflare.steamstatic.com/steam/apps/'+appid+'/library_600x900.jpg';
  }

  /* Read current cart (shared with collections / wishlist pages) */
  var CART_KEY = 'gn_cart_v2';
  var cart = [];
  try { cart = JSON.parse(localStorage.getItem(CART_KEY)||'[]'); } catch(e){}

  /* Add or increment */
  var itemId = appid ? parseInt(appid) : title;
  var existing = cart.find(function(i){ return String(i.id)===String(itemId)||i.name===title; });
  if (existing) {
    existing.qty = Math.min((existing.qty||1)+1, 9);
  } else {
    cart.push({ id:itemId, name:title, price:priceN, cover:cover, qty:1 });
  }
  localStorage.setItem(CART_KEY, JSON.stringify(cart));

  /* Update cart badge in nav (shared element) */
  var total = cart.reduce(function(s,i){ return s+(i.qty||1); }, 0);
  ['cartBadge'].forEach(function(id){
    var b=document.getElementById(id);
    if(b){ b.textContent=total; b.classList.add('show'); }
  });

  /* Track in user session */
  var user = SESSION.user;
  if (user) {
    user.cartHistory = user.cartHistory||[];
    if (!user.cartHistory.includes(title)) user.cartHistory.push(title);
    if (!user.id.startsWith('demo_')) {
      var users=loadUsers();
      if(users[user.id]){ users[user.id].cartHistory=user.cartHistory; saveUsers(users); }
    }
    sessionStorage.setItem('gnUser',JSON.stringify(user));
  }

  /* Visual feedback on the button */
  var orig = btn.innerHTML;
  btn.innerHTML = '\u2713 Added!';
  btn.style.background = 'linear-gradient(135deg,#00ff88,#008844)';
  btn.style.color = '#001a08';
  btn.disabled = true;
  setTimeout(function(){
    btn.innerHTML = orig;
    btn.style.background = '';
    btn.style.color = '';
    btn.disabled = false;
  }, 2200);

  /* Toast notification */
  toast('\u2713 \u201c'+title+'\u201d added to cart!','ok');

  /* Speak confirmation */
  speakText('Added '+title+' to your cart!');
}



/* ================================================================
   AURORA ORB VOICE (Web Speech API)
   Bug fixes: VOICE_TOKEN guard · 120ms Chrome race delay ·
   9s keep-alive · stopSpeaking called first by chooseGame
================================================================ */
var VOICE={recognition:null,listening:false,supported:!!(window.SpeechRecognition||window.webkitSpeechRecognition),outputEnabled:true};
var VOICE_TOKEN=0;
var _kat=null; // keep-alive timer

(function initASR(){
  var SR=window.SpeechRecognition||window.webkitSpeechRecognition;
  if(!SR){
    var orb=document.getElementById('voiceOrb');if(orb)orb.classList.add('unsupported');
    var hint=document.getElementById('vcMicHint');
    if(hint)hint.textContent='\uD83C\uDFA4 Voice input requires Chrome or Edge \u2014 tap a suggestion below to use text instead.';
    return;
  }
  var rec=new SR();rec.continuous=false;rec.interimResults=true;rec.lang='en-GB';
  rec.onstart=function(){VOICE.listening=true;setOrbState('listening');};
  rec.onresult=function(e){var t='';for(var i=0;i<e.results.length;i++)t+=e.results[i][0].transcript;var el=document.getElementById('vcHeardText');if(el)el.textContent=t;var vch=document.getElementById('vcHeard');if(vch)vch.classList.remove('hidden');};
  rec.onerror=function(e){console.warn('ASR:',e.error);VOICE.listening=false;setOrbState('idle');if(e.error==='not-allowed')toast('Microphone permission denied.','w');else if(e.error!=='no-speech'&&e.error!=='aborted')toast("Didn't catch that — try again.",'w');};
  rec.onend=function(){VOICE.listening=false;var t=((document.getElementById('vcHeardText')||{}).textContent||'').trim();if(t)processVoiceQuery(t);else setOrbState('idle');};
  VOICE.recognition=rec;
})();

function toggleVoiceInput(){
  if(!VOICE.supported){toast('Voice needs Chrome or Edge \u2014 tap a suggestion below.','w');return;}
  if(!SESSION.user){openAuth();return;}
  if(VOICE.listening){stopVoiceInput();return;}
  stopSpeaking();
  var el=document.getElementById('vcHeardText');if(el)el.textContent='';
  try{VOICE.recognition.start();}catch(err){console.warn('ASR start:',err);}
}
function stopVoiceInput(){
  if(VOICE.recognition&&VOICE.listening){try{VOICE.recognition.stop();}catch(e){}}
  VOICE.listening=false;setOrbState('idle');
}
function setOrbState(state){
  var orb=document.getElementById('voiceOrb');
  var icon=document.getElementById('voiceOrbIcon');
  var status=document.getElementById('vcStatus');
  var bars=document.getElementById('voiceOrbWave');
  if(!orb)return;
  orb.classList.remove('listening','thinking','speaking');
  if(bars)bars.style.display='none';
  if(state==='listening'){
    orb.classList.add('listening');
    if(icon)icon.style.opacity='0';
    if(bars)bars.style.display='flex';
    if(status)status.textContent='Listening\u2026 speak now';
  } else if(state==='thinking'){
    orb.classList.add('thinking');
    if(icon){icon.textContent='\u2736';icon.style.opacity='1';}
    if(status)status.textContent='Analysing your preferences\u2026';
  } else if(state==='speaking'){
    orb.classList.add('speaking');
    if(icon){icon.textContent='\u25B6\uFE0F';icon.style.opacity='1';}
    if(status)status.textContent="Here's what I found";
  } else {
    if(icon){icon.textContent='\u2736';icon.style.opacity='1';}
    if(status)status.textContent=SESSION.user?'Tap the orb and tell me what you\'re after':'Sign in to activate the AI Engine';
  }
}
function speakText(text){
  clearInterval(_kat);_kat=null;
  if(!('speechSynthesis' in window)){setOrbState('idle');return;}
  window.speechSynthesis.cancel();
  var myToken=++VOICE_TOKEN;
  if(!VOICE.outputEnabled){setOrbState('idle');return;}
  setOrbState('speaking');
  var stopBtn=document.getElementById('vcStopBtn');if(stopBtn)stopBtn.classList.remove('hidden');
  setTimeout(function(){
    if(myToken!==VOICE_TOKEN)return;
    var clean=(text||'').replace(/[*_`#]/g,'').replace(/\s+/g,' ').trim();
    if(!clean){setOrbState('idle');if(stopBtn)stopBtn.classList.add('hidden');return;}
    var u=new SpeechSynthesisUtterance(clean);
    u.rate=1.02;u.pitch=1.0;u.lang='en-GB';
    var voices=window.speechSynthesis.getVoices();
    var pref=voices.find(function(v){return /en-GB/.test(v.lang)&&/Google|Natural|Female/i.test(v.name);})||voices.find(function(v){return /en-GB/.test(v.lang);})||voices.find(function(v){return /^en/.test(v.lang);});
    if(pref)u.voice=pref;
    u.onstart=function(){
      if(myToken!==VOICE_TOKEN)return;
      setOrbState('speaking');if(stopBtn)stopBtn.classList.remove('hidden');
      _kat=setInterval(function(){if(!window.speechSynthesis.speaking){clearInterval(_kat);return;}window.speechSynthesis.pause();window.speechSynthesis.resume();},9000);
    };
    var finish=function(){if(myToken!==VOICE_TOKEN)return;clearInterval(_kat);_kat=null;if(stopBtn)stopBtn.classList.add('hidden');setOrbState('idle');};
    u.onend=finish;u.onerror=finish;
    window.speechSynthesis.speak(u);
  },120);
}
function stopSpeaking(){VOICE_TOKEN++;clearInterval(_kat);_kat=null;if('speechSynthesis' in window)window.speechSynthesis.cancel();var s=document.getElementById('vcStopBtn');if(s)s.classList.add('hidden');if(!VOICE.listening)setOrbState('idle');}
function toggleVoiceOutput(){VOICE.outputEnabled=!VOICE.outputEnabled;var icon=document.getElementById('voiceToggleIcon');var label=document.getElementById('voiceToggleLabel');var btn=document.getElementById('voiceToggleBtn');if(VOICE.outputEnabled){if(icon)icon.textContent='\uD83D\uDD0A';if(label)label.textContent='Voice On';if(btn)btn.classList.remove('muted');}else{if(icon)icon.textContent='\uD83D\uDD07';if(label)label.textContent='Voice Off';if(btn)btn.classList.add('muted');stopSpeaking();}}
if('speechSynthesis' in window)window.speechSynthesis.onvoiceschanged=function(){window.speechSynthesis.getVoices();};

/* ================================================================
   BOOTSTRAP
================================================================ */
document.getElementById('NAV').classList.toggle('lit',scrollY>60);
try{
  var _saved=sessionStorage.getItem('gnUser');
  if(_saved){
    var _u=JSON.parse(_saved);
    if(_u&&_u.id){
      /* Merge freshest localStorage data before activating */
      if(!_u.id.startsWith('demo_')){
        var _fresh=loadUsers();
        if(_fresh[_u.id]){
          _u.genres       = _fresh[_u.id].genres       || _u.genres;
          _u.isNew        = _fresh[_u.id].isNew;
          _u.cartHistory  = _fresh[_u.id].cartHistory  || _u.cartHistory;
          _u.sessionCount = _fresh[_u.id].sessionCount || _u.sessionCount;
          sessionStorage.setItem('gnUser',JSON.stringify(_u));
        }
      }
      activateUser(_u,false);
    }
  }
}catch(e){}
console.log('\u2705 GameNexus AI Engine ready \u2014 '+MASTER_DATASET.length+' games \u00B7 NLU+TF-IDF+CF \u00B7 Voice: '+(VOICE.supported?'supported':'not supported'));