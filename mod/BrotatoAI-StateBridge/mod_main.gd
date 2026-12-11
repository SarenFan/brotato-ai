extends Node

const MOD_LOG_NAME := "BrotatoAI-StateBridge:Main"
const UDP_HOST := "127.0.0.1"
const STATE_PORT := 5055
const CMD_PORT := 5056
const SEND_EVERY_N_TICKS := 2  # ~30 Hz at 60 FPS physics
const WATCHDOG_TIMEOUT_SEC := 1.5
const UI_STEP_INTERVAL_SEC := 0.42

var _state_udp := PacketPeerUDP.new()
var _cmd_udp := PacketPeerUDP.new()
var _tick := 0
var _state_ready := false
var _cmd_ready := false

# Live control state (driven by Python over UDP 5056)
var _last_cmd_ms := 0
var _auto_ui := false
var _bandit_ui := false
var _current_action := 0
var _target_time_scale := 1.0
var _held_actions := {}
var _last_ui_step_ms := 0
var _shop_buys_this_visit := 0
var _shop_rerolls_this_visit := 0
var _locked_cards_this_visit := {}
var _last_scene_name := ""

# Pending UI pick / shop macro-action from Python
var _pending_pick_cat := ""
var _pending_pick_idx := -1
var _pending_shop_action := ""
var _pending_shop_idx := -1

const ACTION_TO_INPUTS := {
	0: [],
	1: ["button_move_up"],
	2: ["button_move_up", "button_move_right"],
	3: ["button_move_right"],
	4: ["button_move_down", "button_move_right"],
	5: ["button_move_down"],
	6: ["button_move_down", "button_move_left"],
	7: ["button_move_left"],
	8: ["button_move_up", "button_move_left"],
}


func _ready() -> void:
	pause_mode = Node.PAUSE_MODE_PROCESS
	var err: int = _state_udp.set_dest_address(UDP_HOST, STATE_PORT)
	if err == OK:
		_state_ready = true
		print("[BrotatoAI] UDP state stream ready -> %s:%d" % [UDP_HOST, STATE_PORT])
	else:
		push_error("[BrotatoAI] Failed to set UDP state dest: %d" % err)

	var lerr: int = _cmd_udp.listen(CMD_PORT, UDP_HOST)
	if lerr == OK:
		_cmd_ready = true
		print("[BrotatoAI] UDP command listener ready on %s:%d" % [UDP_HOST, CMD_PORT])
	else:
		push_error("[BrotatoAI] Failed to listen on UDP cmd port %d: %d" % [CMD_PORT, lerr])


func _physics_process(_delta: float) -> void:
	_poll_commands()

	var now_ms: int = OS.get_ticks_msec()
	var active: bool = (_last_cmd_ms > 0) and ((now_ms - _last_cmd_ms) <= int(WATCHDOG_TIMEOUT_SEC * 1000.0))
	if not active:
		if not _held_actions.empty() or _auto_ui or Engine.time_scale != 1.0:
			_release_all_inputs()
			_auto_ui = false
			_bandit_ui = false
			_target_time_scale = 1.0
			Engine.time_scale = 1.0
	else:
		var tree: SceneTree = get_tree()
		var scene = tree.current_scene if tree != null else null
		var scene_name: String = str(scene.name) if scene != null else ""
		if scene_name != _last_scene_name:
			_last_scene_name = scene_name
			_shop_buys_this_visit = 0
			_shop_rerolls_this_visit = 0
			_locked_cards_this_visit.clear()
			_pending_shop_action = ""
			_pending_shop_idx = -1

		var mode: String = _detect_mode(scene, scene_name)
		if mode == "combat":
			if Engine.time_scale != _target_time_scale:
				Engine.time_scale = _target_time_scale
			_apply_movement_action(_current_action)
		else:
			if Engine.time_scale != 1.0:
				Engine.time_scale = 1.0
			_release_all_inputs()
			if _auto_ui and (now_ms - _last_ui_step_ms) >= int(UI_STEP_INTERVAL_SEC * 1000.0):
				_last_ui_step_ms = now_ms
				_step_auto_ui(scene, scene_name, mode)

	if not _state_ready:
		return
	_tick += 1
	if _tick % SEND_EVERY_N_TICKS != 0:
		return

	var packet: Dictionary = _build_packet()
	_state_udp.put_packet(JSON.print(packet).to_utf8())


func _poll_commands() -> void:
	if not _cmd_ready:
		return
	while _cmd_udp.get_available_packet_count() > 0:
		var raw: String = _cmd_udp.get_packet().get_string_from_utf8()
		var parsed: JSONParseResult = JSON.parse(raw)
		if parsed.error != OK or not (parsed.result is Dictionary):
			continue
		var msg: Dictionary = parsed.result
		var cmd: String = str(msg.get("cmd", ""))
		if cmd == "stop":
			_last_cmd_ms = 0
			_auto_ui = false
			_bandit_ui = false
			_current_action = 0
			_target_time_scale = 1.0
			_pending_pick_cat = ""
			_pending_pick_idx = -1
			_pending_shop_action = ""
			_pending_shop_idx = -1
			Engine.time_scale = 1.0
			_release_all_inputs()
		elif cmd == "move":
			_last_cmd_ms = OS.get_ticks_msec()
			_current_action = int(msg.get("action", 0))
			_auto_ui = bool(msg.get("auto_ui", false))
			_bandit_ui = bool(msg.get("bandit_ui", false))
			_target_time_scale = clamp(float(msg.get("time_scale", 1.0)), 1.0, 8.0)
		elif cmd == "ui_pick":
			_last_cmd_ms = OS.get_ticks_msec()
			_pending_pick_cat = str(msg.get("category", ""))
			_pending_pick_idx = int(msg.get("idx", -1))
		elif cmd == "shop_action":
			_last_cmd_ms = OS.get_ticks_msec()
			_pending_shop_action = str(msg.get("action", ""))
			_pending_shop_idx = int(msg.get("idx", -1))


func _apply_movement_action(action: int) -> void:
	var want_list: Array = ACTION_TO_INPUTS.get(action, [])
	var want := {}
	for a in want_list:
		want[a] = true
	for a in _held_actions.keys():
		if not want.has(a):
			Input.action_release(a)
			_held_actions.erase(a)
	for a in want.keys():
		if not _held_actions.has(a):
			Input.action_press(a, 1.0)
			_held_actions[a] = true


func _release_all_inputs() -> void:
	for a in _held_actions.keys():
		Input.action_release(a)
	_held_actions.clear()


func _detect_mode(scene: Node, scene_name: String) -> String:
	if scene == null:
		return "menu"
	if scene_name == "Main":
		var challenge = scene.get_node_or_null("UI/ChallengeCompletedUI")
		if challenge != null and challenge.visible:
			return "popup"
		var popup = scene.get_node_or_null("UI/InfoPopup")
		if popup != null and popup.visible:
			return "popup"
		var upgrades = scene.get_node_or_null("UI/UpgradesUI")
		if upgrades != null and upgrades.visible:
			return "level_up"
		var retry = scene.get_node_or_null("UI/RetryWave")
		if retry != null and retry.visible:
			return "dead"
		return "combat"
	var low: String = scene_name.to_lower()
	if "shop" in low:
		return "shop"
	if "end" in low or "game_over" in low or "lost" in low or "won" in low:
		return "dead"
	return "menu"


# ---------------- Live RunData Stats (Deficits, Gold, Equipped Weapons) ----------------

func _read_run_stats() -> Dictionary:
	var stats := {
		"character": "",
		"wave": 0,
		"gold": 0,
		"weapons": [],
		"weapon_sets": [],
		"max_hp": 15,
		"armor": 0,
		"dodge": 0,
		"life_steal": 0,
		"hp_regen": 0,
		"attack_speed": 0,
		"melee_damage": 0,
		"ranged_damage": 0,
		"elemental_damage": 0,
		"percent_damage": 0,
		"crit_chance": 0,
		"engineering": 0,
		"range": 0,
		"speed": 0,
		"luck": 0,
		"harvesting": 0,
		"run_won": false,
		"owned_synergies": {
			"total_items": 0,
			"trees": 0,
			"turrets": 0,
			"burn": 0,
			"explosive": 0,
			"pierce_bounce": 0
		}
	}
	var rd = get_node_or_null("/root/RunData")
	if rd == null:
		return stats
	var cw = rd.get("current_wave")
	if cw != null:
		stats["wave"] = int(cw)
	if rd.has_method("is_run_won"):
		stats["run_won"] = bool(rd.call("is_run_won"))
	elif rd.get("is_run_won") != null:
		stats["run_won"] = bool(rd.get("is_run_won"))
	var pds = rd.get("players_data")
	if not (pds is Array) or pds.empty():
		return stats
	var pd = pds[0]
	if pd == null:
		return stats

	var g = pd.get("gold")
	if g != null:
		stats["gold"] = int(g)
	var ch = pd.get("current_character")
	if ch != null and ch.get("my_id") != null:
		stats["character"] = _slugify(str(ch.get("my_id")))
	var weps = pd.get("weapons")
	if weps is Array:
		var wlist := []
		var wsets := []
		for w in weps:
			if w != null and w.get("my_id") != null:
				wlist.append(_slugify(str(w.get("my_id"))))
				var s_arr = w.get("sets")
				if s_arr is Array:
					for s_obj in s_arr:
						if s_obj != null and s_obj.get("my_id") != null:
							wsets.append(_slugify(str(s_obj.get("my_id"))))
		stats["weapons"] = wlist
		stats["weapon_sets"] = wsets
	var owned = pd.get("items")
	if owned is Array:
		var syn_total: int = 0
		var syn_trees: int = 0
		var syn_turrets: int = 0
		var syn_burn: int = 0
		var syn_expl: int = 0
		var syn_pierce: int = 0
		for it in owned:
			if it == null:
				continue
			syn_total += 1
			var iid_raw = it.get("my_id")
			if iid_raw == null:
				continue
			var iid: String = _slugify(str(iid_raw))
			if "tree" in iid or "lumberjack" in iid or "pocket_factory" in iid:
				syn_trees += 1
			if "turret" in iid or "mine" in iid or "structure" in iid or "pocket_factory" in iid:
				syn_turrets += 1
			if "sausage" in iid or "snake" in iid or "fire" in iid or "burn" in iid or "eye_surgery" in iid:
				syn_burn += 1
			if "rip_and_tear" in iid or "spicy_sauce" in iid or "explos" in iid or "dynamite" in iid or "cyberball" in iid:
				syn_expl += 1
			if "bandana" in iid or "ricochet" in iid or "baby_with_a_beard" in iid or "pumpkin" in iid:
				syn_pierce += 1
		stats["owned_synergies"] = {
			"total_items": syn_total,
			"trees": syn_trees,
			"turrets": syn_turrets,
			"burn": syn_burn,
			"explosive": syn_expl,
			"pierce_bounce": syn_pierce
		}
	var eff = pd.get("effects")
	var keys = get_node_or_null("/root/Keys")
	if eff is Dictionary:
		# RunData.effects["stat_max_hp"] already stores exact displayed Max HP (no +10 offset!)
		stats["max_hp"] = max(1, _read_effect_stat(eff, keys, "stat_max_hp"))
		stats["armor"] = _read_effect_stat(eff, keys, "stat_armor")
		stats["dodge"] = _read_effect_stat(eff, keys, "stat_dodge")
		stats["life_steal"] = _read_effect_stat(eff, keys, "stat_lifesteal")
		stats["hp_regen"] = _read_effect_stat(eff, keys, "stat_hp_regeneration")
		stats["attack_speed"] = _read_effect_stat(eff, keys, "stat_attack_speed")
		stats["melee_damage"] = _read_effect_stat(eff, keys, "stat_melee_damage")
		stats["ranged_damage"] = _read_effect_stat(eff, keys, "stat_ranged_damage")
		stats["elemental_damage"] = _read_effect_stat(eff, keys, "stat_elemental_damage")
		stats["percent_damage"] = _read_effect_stat(eff, keys, "stat_percent_damage")
		stats["crit_chance"] = _read_effect_stat(eff, keys, "stat_crit_chance")
		stats["engineering"] = _read_effect_stat(eff, keys, "stat_engineering")
		stats["range"] = _read_effect_stat(eff, keys, "stat_range")
		stats["speed"] = _read_effect_stat(eff, keys, "stat_speed")
		stats["luck"] = _read_effect_stat(eff, keys, "stat_luck")
		stats["harvesting"] = _read_effect_stat(eff, keys, "stat_harvesting")
	return stats


func _read_effect_stat(eff: Dictionary, keys: Node, stat_name: String) -> int:
	if keys != null:
		var h = keys.get(stat_name + "_hash")
		if h != null and eff.has(h):
			return int(eff[h])
	var sh: int = stat_name.hash()
	if eff.has(sh):
		return int(eff[sh])
	if eff.has(stat_name):
		return int(eff[stat_name])
	return 0


# ---------------- Shop State Collection (Buy / Reroll / Lock / Combine / Recycle / Go) ----------------

func _collect_shop_state(scene: Node) -> Dictionary:
	var out := {
		"gold": 0,
		"reroll_cost": 0,
		"can_reroll": false,
		"rerolls_used": _shop_rerolls_this_visit,
		"buys_used": _shop_buys_this_visit,
		"cards": [],
		"equipped_weapons": [],
		"buy_nodes": [],
		"lock_nodes": [],
		"weapon_nodes": [],
		"reroll_node": null,
		"go_node": null
	}
	if scene == null:
		return out

	var rstats: Dictionary = _read_run_stats()
	var shop_gold: int = int(rstats.get("gold", 0))
	if shop_gold == 0:
		var gl = _find_node_by_name(scene, "goldlabel")
		if gl != null and "text" in gl:
			shop_gold = _extract_first_int(str(gl.text))
	out["gold"] = shop_gold

	# Read character's max allowed weapon tier (e.g. Wildling caps at Tier 2, normal = Tier 4!)
	var max_wep_tier: int = 4
	var rd_t = get_node_or_null("/root/RunData")
	if rd_t != null:
		var pds_t = rd_t.get("players_data")
		if pds_t is Array and not pds_t.empty() and pds_t[0] != null:
			var mwt = pds_t[0].get("max_weapon_tier")
			if mwt != null and int(mwt) >= 0:
				max_wep_tier = int(mwt) + 1
	if str(rstats.get("character", "")) == "character_wildling":
		max_wep_tier = min(max_wep_tier, 2)
	out["max_weapon_tier"] = max_wep_tier

	# Collect equipped weapon tiles from WeaponsContainer (for Combine & Recycle!)
	var equipped_list := []
	var weapon_nodes := []
	var id_counts := {}
	var wep_container: Node = _find_node_by_name(scene, "weaponscontainer")
	if wep_container != null:
		var w_elems: Array = _find_unlocked_inventory_elements(wep_container)
		for wel in w_elems:
			var witem = wel.get("item")
			if witem == null:
				continue
			var wid_str: String = ""
			if witem.get("my_id") != null:
				wid_str = _slugify(str(witem.get("my_id")))
			if wid_str == "":
				continue
			var tier_val: int = int(witem.get("tier")) + 1 if witem.get("tier") != null else _infer_tier_from_id(wid_str)
			id_counts[wid_str] = int(id_counts.get(wid_str, 0)) + 1
			equipped_list.append({
				"idx": weapon_nodes.size(),
				"id": wid_str,
				"tier": tier_val,
				"can_combine": false
			})
			weapon_nodes.append(wel)
		for ew in equipped_list:
			var ewid: String = str(ew["id"])
			var etier: int = int(ew["tier"])
			if etier < max_wep_tier and int(id_counts.get(ewid, 0)) >= 2:
				ew["can_combine"] = true
	out["equipped_weapons"] = equipped_list
	out["weapon_nodes"] = weapon_nodes
	var equipped_count: int = equipped_list.size()
	if equipped_count == 0:
		equipped_count = rstats.get("weapons", []).size()

	for b in _find_buttons_by_name(scene, "rerollbutton"):
		if is_instance_valid(b) and b.is_visible_in_tree():
			out["reroll_node"] = b
			var rcost: int = _extract_first_int(_collect_text(b))
			out["reroll_cost"] = rcost
			out["can_reroll"] = (not b.disabled) and (rcost <= shop_gold)
			break

	for b in _find_buttons_by_name(scene, "gobutton"):
		if _is_clickable(b):
			out["go_node"] = b
			break

	var shop_items: Array = _find_nodes_by_name_prefix(scene, "shopitem")
	var cards := []
	var buy_nodes := []
	var lock_nodes := []
	var ban_nodes := []
	var shop_item_nodes := []
	for item in shop_items:
		if not (item is Control) or not item.is_visible_in_tree():
			continue
		var buy_btn: BaseButton = _find_buy_button_any(item)
		if buy_btn == null or not buy_btn.is_visible_in_tree():
			continue
		var lock_btn: BaseButton = _find_button_named(item, "lockbutton")
		var ban_btn: BaseButton = _find_button_named(item, "banbutton")
		var desc_node: Node = item.get_node_or_null("PanelContainer/MarginContainer/VBoxContainer/ItemDescription")
		if desc_node == null:
			desc_node = _find_node_by_name(item, "itemdescription")
		var item_data = item.get("item_data")
		if item_data == null and desc_node != null:
			item_data = desc_node.get("item_data")
		var id_str: String = ""
		var is_wep_data: bool = false
		var card_tier: int = 1
		var card_sets := []
		if item_data != null:
			var wid = item_data.get("weapon_id")
			if wid != null and str(wid) != "":
				is_wep_data = true
			if item_data.get("tier") != null:
				card_tier = int(item_data.get("tier")) + 1
			if item_data.get("my_id") != null:
				id_str = _slugify(str(item_data.get("my_id")))
			elif wid != null:
				id_str = _slugify(str(wid))
			var s_arr2 = item_data.get("sets")
			if s_arr2 is Array:
				for s_obj2 in s_arr2:
					if s_obj2 != null and s_obj2.get("my_id") != null:
						card_sets.append(_slugify(str(s_obj2.get("my_id"))))
		if id_str == "":
			var name_src: Node = desc_node if desc_node != null else item
			id_str = _slugify(_first_label_text(name_src))
			card_tier = _infer_tier_from_id(id_str)
		if id_str == "":
			id_str = "shop_item_%d" % cards.size()
		var desc_src: Node = desc_node if desc_node != null else item
		var desc_text: String = _collect_text(desc_src).substr(0, 260)
		var price: int = _extract_first_int(_collect_text(buy_btn))
		var is_wep: bool = is_wep_data or id_str.begins_with("weapon_") or ("damage:" in desc_text.to_lower() and "cooldown:" in desc_text.to_lower())

		# Exact affordability check! Brotato's BuyButton stays enabled (red text) even when gold < price.
		var affordable: bool = (not buy_btn.disabled) and (price <= shop_gold)
		var slot_blocked: bool = false
		if is_wep and card_tier > max_wep_tier:
			slot_blocked = true
		elif is_wep and equipped_count >= 6:
			var can_auto_combine: bool = (card_tier < max_wep_tier) and (int(id_counts.get(id_str, 0)) >= 1)
			if not can_auto_combine:
				slot_blocked = true

		var can_buy: bool = affordable and (not slot_blocked)
		var native_locked = item.get("locked")
		var already_locked: bool = _locked_cards_this_visit.has(id_str) or (native_locked != null and bool(native_locked))
		var can_lock: bool = (lock_btn != null) and _is_clickable(lock_btn) and (not already_locked)
		var can_ban: bool = (ban_btn != null) and _is_clickable(ban_btn) and (not is_wep)
		cards.append({
			"idx": cards.size(),
			"id": id_str,
			"is_weapon": is_wep,
			"tier": card_tier,
			"sets": card_sets,
			"price": price,
			"affordable": affordable,
			"slot_blocked": slot_blocked,
			"can_buy": can_buy,
			"can_lock": can_lock,
			"can_ban": can_ban,
			"is_locked": already_locked,
			"text": desc_text
		})
		buy_nodes.append(buy_btn)
		lock_nodes.append(lock_btn)
		ban_nodes.append(ban_btn)
		shop_item_nodes.append(item)

	out["cards"] = cards
	out["buy_nodes"] = buy_nodes
	out["lock_nodes"] = lock_nodes
	out["ban_nodes"] = ban_nodes
	out["shop_item_nodes"] = shop_item_nodes
	return out


func _infer_tier_from_id(id_str: String) -> int:
	if id_str.ends_with("_4") or id_str.ends_with("_iv"):
		return 4
	if id_str.ends_with("_3") or id_str.ends_with("_iii"):
		return 3
	if id_str.ends_with("_2") or id_str.ends_with("_ii"):
		return 2
	return 1


# ---------------- UI Option Collection (Character / Weapon / Upgrades) ----------------

func _collect_ui_options(scene: Node, scene_name: String, mode: String) -> Dictionary:
	var result := {"category": "", "options": [], "nodes": []}
	if scene == null:
		return result
	var low: String = scene_name.to_lower()

	if mode == "menu" and ("character" in low or "weapon" in low):
		var cat: String = "character" if "character" in low else "weapon"
		var req_prefix: String = "character_" if cat == "character" else "weapon_"
		var elems: Array = _find_unlocked_inventory_elements(scene)
		var opts := []
		var nodes := []
		for el in elems:
			var item = el.get("item")
			var id_str: String = _slugify(str(item.get("my_id")))
			if id_str == "" or "random" in id_str or "locked" in id_str:
				continue
			if not id_str.begins_with(req_prefix):
				continue
			opts.append({"idx": nodes.size(), "id": id_str})
			nodes.append(el)
		result["category"] = cat
		result["options"] = opts
		result["nodes"] = nodes
		return result

	if mode == "level_up":
		var upgrades = scene.get_node_or_null("UI/UpgradesUI")
		if upgrades != null and upgrades.visible:
			# 1. Check Crate Drop screen (TakeButton / DiscardButton visible) FIRST
			var take_btns: Array = _find_buttons_by_name(upgrades, "takebutton")
			var discard_btns: Array = _find_buttons_by_name(upgrades, "discardbutton")
			var take_b: BaseButton = null
			var disc_b: BaseButton = null
			for tb in take_btns:
				if _is_clickable(tb):
					take_b = tb
					break
			for db in discard_btns:
				if _is_clickable(db):
					disc_b = db
					break
			if take_b != null:
				var crate_scope: Node = take_b.get_parent()
				if crate_scope != null and crate_scope.get_parent() != null:
					crate_scope = crate_scope.get_parent()
				var crate_desc: Node = _find_visible_node_by_name(crate_scope if crate_scope != null else upgrades, "itemdescription")
				if crate_desc == null:
					crate_desc = _find_visible_node_by_name(upgrades, "itemdescription")
				var crate_txt: String = _collect_text(crate_desc if crate_desc != null else upgrades).substr(0, 260)
				var crate_id: String = ""
				if crate_desc != null:
					var c_idata = crate_desc.get("item_data")
					if c_idata != null and c_idata.get("my_id") != null:
						crate_id = _slugify(str(c_idata.get("my_id")))
				if crate_id == "":
					crate_id = _slugify(_first_label_text(crate_desc if crate_desc != null else upgrades))
				if crate_id == "" or crate_id == "item_name":
					crate_id = "crate_item"
				var c_opts := [{"idx": 0, "id": "take_" + crate_id, "action": "take", "text": crate_txt}]
				var c_nodes := [take_b]
				if disc_b != null:
					var rec_val: int = _extract_first_int(_collect_text(disc_b))
					c_opts.append({"idx": 1, "id": "recycle_" + crate_id, "action": "recycle", "recycle_gold": rec_val, "text": crate_txt})
					c_nodes.append(disc_b)
				result["category"] = "crate"
				result["options"] = c_opts
				result["nodes"] = c_nodes
				return result

			# 2. Standard Level-Up Upgrade screen (4 ChooseButtons + optional RerollButton!)
			var choose_btns: Array = _find_buttons_by_name(upgrades, "choosebutton")
			var opts := []
			var nodes := []
			for b in choose_btns:
				if not _is_clickable(b):
					continue
				var card_root: Node = b.get_parent().get_parent()
				var label_txt: String = _first_label_text(card_root)
				var id_str: String = _slugify(label_txt)
				if id_str == "":
					id_str = "upgrade_%d" % nodes.size()
				var card_text: String = _collect_text(card_root).substr(0, 180)
				opts.append({"idx": nodes.size(), "id": id_str, "text": card_text})
				nodes.append(b)
			# Include Level-Up RerollButton if clickable & affordable!
			var rstats_u: Dictionary = _read_run_stats()
			var u_gold: int = int(rstats_u.get("gold", 0))
			for rb in _find_buttons_by_name(upgrades, "rerollbutton"):
				if _is_clickable(rb):
					var rcost_u: int = _extract_first_int(_collect_text(rb))
					if rcost_u <= u_gold:
						opts.append({"idx": nodes.size(), "id": "reroll_upgrade", "is_reroll": true, "cost": rcost_u, "text": ""})
						nodes.append(rb)
					break
			result["category"] = "upgrade"
			result["options"] = opts
			result["nodes"] = nodes
		return result

	return result


func _step_auto_ui(scene: Node, scene_name: String, mode: String) -> void:
	if scene == null:
		return
	var low: String = scene_name.to_lower()

	# 0. Unlock / info popups inside Main
	if mode == "popup":
		if _press_button_matching(scene, ["ok", "confirm", "continue", "close"]):
			return
		_pulse_ui_accept()
		return

	# 1. Shop macro-actions driven by Python ShopAgent (buy / reroll / lock / ban / combine / recycle / go)
	if mode == "shop":
		var sinfo: Dictionary = _collect_shop_state(scene)
		if _bandit_ui:
			if _pending_shop_action == "":
				return
			var act: String = _pending_shop_action
			var sidx: int = _pending_shop_idx
			_pending_shop_action = ""
			_pending_shop_idx = -1

			# Close any lingering weapon ItemPopup before non-weapon actions
			if act != "combine" and act != "recycle":
				_close_shop_item_popup(scene)

			if act == "buy":
				var bnodes: Array = sinfo["buy_nodes"]
				var cards_b: Array = sinfo["cards"]
				if sidx >= 0 and sidx < bnodes.size() and bool(cards_b[sidx]["can_buy"]) and _is_clickable(bnodes[sidx]):
					_shop_buys_this_visit += 1
					bnodes[sidx].emit_signal("pressed")
					return
			elif act == "reroll":
				var rbtn = sinfo["reroll_node"]
				if rbtn != null and bool(sinfo["can_reroll"]) and _is_clickable(rbtn):
					_shop_rerolls_this_visit += 1
					rbtn.emit_signal("pressed")
					return
			elif act == "lock":
				var lnodes: Array = sinfo["lock_nodes"]
				var cards_l: Array = sinfo["cards"]
				if sidx >= 0 and sidx < lnodes.size() and lnodes[sidx] != null and _is_clickable(lnodes[sidx]):
					_locked_cards_this_visit[cards_l[sidx]["id"]] = true
					lnodes[sidx].emit_signal("pressed")
					return
			elif act == "ban":
				var snodes: Array = sinfo["shop_item_nodes"]
				if sidx >= 0 and sidx < snodes.size() and is_instance_valid(snodes[sidx]):
					if snodes[sidx].has_method("ban_item"):
						snodes[sidx].call("ban_item")
						return
					var bannodes: Array = sinfo["ban_nodes"]
					if sidx < bannodes.size() and bannodes[sidx] != null and _is_clickable(bannodes[sidx]):
						bannodes[sidx].emit_signal("pressed")
						return
			elif act == "combine":
				_execute_weapon_popup_action(scene, sinfo["weapon_nodes"], sidx, "combine")
				return
			elif act == "recycle":
				_execute_weapon_popup_action(scene, sinfo["weapon_nodes"], sidx, "recycle")
				return
			elif act == "go":
				var gbtn = sinfo["go_node"]
				if gbtn != null and _is_clickable(gbtn):
					gbtn.emit_signal("pressed")
					return
				_press_button_matching(scene, ["go", "next wave", "wave"])
				return
			return
		else:
			var gbtn2 = sinfo["go_node"]
			if gbtn2 != null and _is_clickable(gbtn2):
				gbtn2.emit_signal("pressed")
			return

	# 3. Character / Weapon / Upgrade screens driven by Python Bandit
	var ui_info: Dictionary = _collect_ui_options(scene, scene_name, mode)
	var cat: String = str(ui_info["category"])
	var nodes: Array = ui_info["nodes"]
	if cat != "" and not nodes.empty():
		if _bandit_ui:
			if _pending_pick_cat == cat and _pending_pick_idx >= 0 and _pending_pick_idx < nodes.size():
				var target: Node = nodes[_pending_pick_idx]
				_pending_pick_cat = ""
				_pending_pick_idx = -1
				_activate_ui_node(target)
			return
		else:
			_activate_ui_node(nodes[0])
			return

	# 4. Death / EndRun / RetryWave -> NewRunButton in bandit mode
	if mode == "dead":
		var order: Array = ["newrunbutton", "restartbutton", "confirmbutton", "okbutton"] if _bandit_ui else ["restartbutton", "confirmbutton", "okbutton", "newrunbutton"]
		for btn_name in order:
			for b in _find_buttons_by_name(scene, btn_name):
				if _is_clickable(b):
					b.emit_signal("pressed")
					return
		if _press_button_matching(scene, ["new run", "restart", "retry", "play again", "continue", "confirm", "ok"]):
			return
		_pulse_ui_accept()
		return

	# 5. Title Screen -> Start / New Run
	if "title" in low:
		if _press_button_matching(scene, ["start", "new run", "play", "resume"]):
			return
		_pulse_ui_accept()
		return

	# 6. Difficulty selection -> Danger 0
	if "difficulty" in low or "danger" in low:
		var elems: Array = _find_unlocked_inventory_elements(scene)
		for el in elems:
			var item = el.get("item")
			if item != null and "0" in str(item.get("my_id")):
				el.emit_signal("element_pressed", el)
				return
		if not elems.empty():
			elems[0].emit_signal("element_pressed", elems[0])
			return
		_pulse_ui_accept()
		return

	# Generic fallback
	if _press_button_matching(scene, ["start", "go", "continue", "confirm", "ok", "yes"]):
		return
	_pulse_ui_accept()


func _activate_ui_node(node: Node) -> void:
	if not is_instance_valid(node):
		return
	if node.has_signal("element_pressed"):
		node.emit_signal("element_pressed", node)
	elif node is BaseButton:
		node.emit_signal("pressed")


func _find_visible_item_popup(scene: Node) -> Node:
	var queue := [scene]
	while not queue.empty():
		var cur: Node = queue.pop_front()
		if cur is Control and cur.is_visible_in_tree() and "itempopup" in str(cur.name).to_lower():
			return cur
		for ch in cur.get_children():
			queue.append(ch)
	return null


func _close_shop_item_popup(scene: Node) -> void:
	var pop: Node = _find_visible_item_popup(scene)
	if pop == null:
		return
	for b in _find_buttons_by_name(pop, "cancelbutton"):
		if _is_clickable(b):
			b.emit_signal("pressed")
			return


func _execute_weapon_popup_action(scene: Node, weapon_nodes: Array, wep_idx: int, action: String) -> void:
	if wep_idx < 0 or wep_idx >= weapon_nodes.size():
		return
	var wel: Node = weapon_nodes[wep_idx]
	if not is_instance_valid(wel):
		return
	# 1. Open ItemPopup for the selected equipped weapon
	wel.emit_signal("element_pressed", wel)
	var pop: Node = _find_visible_item_popup(scene)
	if pop == null:
		return
	# 2. Trigger Combine or Recycle natively
	if action == "combine":
		for b in _find_buttons_by_name(pop, "combinebutton"):
			if _is_clickable(b):
				b.emit_signal("pressed")
				return
	elif action == "recycle":
		if pop.has_method("_recycle"):
			pop.call("_recycle")
			return
		for b in _find_buttons_by_name(pop, "discardbutton"):
			if _is_clickable(b):
				b.emit_signal("pressed")
				return
	# 3. Fallback: close popup cleanly so it never blocks the shop
	_close_shop_item_popup(scene)


func _find_unlocked_inventory_elements(scene: Node) -> Array:
	var elems := []
	var queue := [scene]
	while not queue.empty():
		var cur: Node = queue.pop_front()
		var cname: String = str(cur.name).to_lower()
		if "description" in cname or cname.begins_with("panel") or "infopanel" in cname:
			continue
		if cur is Control and cur.is_visible_in_tree() and cur.has_signal("element_pressed"):
			var item = cur.get("item")
			if item != null and not _is_locked_element(cur):
				elems.append(cur)
		for ch in cur.get_children():
			queue.append(ch)
	return elems


func _is_locked_element(el: Node) -> bool:
	var locked = el.get("is_locked")
	if locked != null and bool(locked):
		return true
	var stack := [el]
	while not stack.empty():
		var cur: Node = stack.pop_back()
		if cur is TextureRect and cur.visible and cur.texture != null:
			var rp: String = str(cur.texture.resource_path).to_lower()
			if "lock" in rp or "padlock" in rp:
				return true
		for ch in cur.get_children():
			stack.append(ch)
	return false


func _find_buy_button_any(node: Node) -> BaseButton:
	for b in _find_buttons_by_name(node, "buybutton"):
		if is_instance_valid(b):
			return b
	for b in _find_all_buttons(node):
		var n: String = str(b.name).to_lower()
		if "lock" in n or "ban" in n or "reroll" in n or "recycle" in n or "dismantle" in n or "steal" in n:
			continue
		return b
	return null


func _find_button_named(node: Node, name_lower: String) -> BaseButton:
	for b in _find_buttons_by_name(node, name_lower):
		if is_instance_valid(b):
			return b
	return null


func _find_node_by_name(root: Node, name_lower: String) -> Node:
	var queue := [root]
	while not queue.empty():
		var cur: Node = queue.pop_front()
		if str(cur.name).to_lower() == name_lower:
			return cur
		for ch in cur.get_children():
			queue.append(ch)
	return null


func _find_visible_node_by_name(root: Node, name_lower: String) -> Node:
	if root == null:
		return null
	var queue := [root]
	while not queue.empty():
		var cur: Node = queue.pop_front()
		if str(cur.name).to_lower() == name_lower:
			if not (cur is Control) or cur.is_visible_in_tree():
				return cur
		for ch in cur.get_children():
			queue.append(ch)
	return null


func _press_button_matching(root: Node, keywords: Array) -> bool:
	var btns: Array = _find_all_buttons(root)
	for kw in keywords:
		for b in btns:
			if not _is_clickable(b):
				continue
			var txt: String = (_collect_text(b) + " " + str(b.name)).to_lower()
			if kw in txt:
				b.emit_signal("pressed")
				return true
	return false


func _pulse_ui_accept() -> void:
	Input.action_press("ui_accept", 1.0)
	Input.action_release("ui_accept")


func _is_clickable(b: BaseButton) -> bool:
	return is_instance_valid(b) and b.is_visible_in_tree() and (not b.disabled)


func _find_all_buttons(root: Node) -> Array:
	var out := []
	var stack := [root]
	while not stack.empty():
		var cur: Node = stack.pop_back()
		if cur is BaseButton:
			out.append(cur)
		for ch in cur.get_children():
			stack.append(ch)
	return out


func _find_buttons_by_name(root: Node, name_lower: String) -> Array:
	var out := []
	for b in _find_all_buttons(root):
		if str(b.name).to_lower() == name_lower:
			out.append(b)
	return out


func _find_nodes_by_name_prefix(root: Node, prefix_lower: String) -> Array:
	var out := []
	var stack := [root]
	while not stack.empty():
		var cur: Node = stack.pop_back()
		if str(cur.name).to_lower().begins_with(prefix_lower):
			out.append(cur)
		for ch in cur.get_children():
			stack.append(ch)
	return out


func _first_label_text(node: Node) -> String:
	if node == null:
		return ""
	var queue := [node]
	while not queue.empty():
		var cur: Node = queue.pop_front()
		if cur is Label:
			var t: String = str(cur.text).strip_edges()
			if t != "" and not t.begins_with("+") and not t.begins_with("-") and not t.is_valid_integer():
				var low: String = t.to_lower()
				if low != "choose" and low != "buy" and low != "lock" and low != "upgrade" and low != "item name":
					return t
		for ch in cur.get_children():
			queue.append(ch)
	return _collect_text(node).substr(0, 32)


func _collect_text(node: Node) -> String:
	if node == null:
		return ""
	var parts := []
	var stack := [node]
	while not stack.empty():
		var cur: Node = stack.pop_back()
		if "text" in cur and cur.text is String and cur.text != "":
			parts.append(cur.text)
		elif "bbcode_text" in cur and cur.bbcode_text is String and cur.bbcode_text != "":
			parts.append(cur.bbcode_text)
		for ch in cur.get_children():
			stack.append(ch)
	return " ".join(parts)


func _slugify(s: String) -> String:
	var out := ""
	var low: String = s.strip_edges().to_lower()
	for i in range(min(40, low.length())):
		var ch: String = low.substr(i, 1)
		if (ch >= "a" and ch <= "z") or (ch >= "0" and ch <= "9"):
			out += ch
		elif ch == " " or ch == "-" or ch == "_":
			if out.length() > 0 and not out.ends_with("_"):
				out += "_"
	return out.strip_edges()


# ---------------- State Serialization (UDP 5055) ----------------

func _build_packet() -> Dictionary:
	var tree: SceneTree = get_tree()
	var scene = tree.current_scene if tree != null else null
	var scene_name: String = str(scene.name) if scene != null else ""
	var mode: String = _detect_mode(scene, scene_name)
	var rstats: Dictionary = _read_run_stats()

	var ui_category := ""
	var ui_options := []
	var shop_payload := {}
	if mode == "shop":
		var sinfo: Dictionary = _collect_shop_state(scene)
		shop_payload = {
			"gold": sinfo["gold"],
			"reroll_cost": sinfo["reroll_cost"],
			"can_reroll": sinfo["can_reroll"],
			"rerolls_used": sinfo["rerolls_used"],
			"buys_used": sinfo["buys_used"],
			"cards": sinfo["cards"],
			"equipped_weapons": sinfo["equipped_weapons"]
		}
	elif mode != "combat":
		var ui_info: Dictionary = _collect_ui_options(scene, scene_name, mode)
		ui_category = str(ui_info["category"])
		ui_options = ui_info["options"]

	var packet := {
		"tick": _tick,
		"mode": mode,
		"scene": scene_name,
		"ui_category": ui_category,
		"ui_options": ui_options,
		"shop_state": shop_payload,
		"run_stats": rstats,
		"wave": int(rstats.get("wave", 0)),
		"time_left": 0.0,
		"arena": {"width": 1600.0, "height": 1200.0},
		"player": {"x": 0.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "hp": 0.0, "max_hp": 1.0, "speed": 300.0, "materials": 0},
		"enemies": [],
		"projectiles": [],
		"spawns": [],
		"pickups": []
	}

	if scene_name != "Main" or scene == null:
		return packet

	var wave_timer = scene.get_node_or_null("WaveTimer")
	if wave_timer != null and "time_left" in wave_timer:
		packet["time_left"] = float(wave_timer.time_left)

	var wave_label = scene.get_node_or_null("UI/HUD/WaveContainer/CurrentWaveLabel")
	if wave_label != null and "text" in wave_label:
		var lbl_w: int = _extract_first_int(str(wave_label.text))
		if lbl_w > 0:
			packet["wave"] = lbl_w

	var tilemap = scene.get_node_or_null("TileMap")
	if tilemap != null and tilemap.has_method("get_used_rect") and "cell_size" in tilemap:
		var used: Rect2 = tilemap.get_used_rect()
		var cs: Vector2 = tilemap.cell_size
		if used.size.x > 0 and used.size.y > 0:
			var tl: Vector2 = tilemap.global_position + Vector2(used.position.x * cs.x, used.position.y * cs.y)
			packet["arena"] = {
				"min_x": float(tl.x),
				"min_y": float(tl.y),
				"width": float(used.size.x * cs.x),
				"height": float(used.size.y * cs.y)
			}

	var entities_node = scene.get_node_or_null("Entities")
	if entities_node != null:
		var enemies := []
		var found_player := false
		for child in entities_node.get_children():
			if not is_instance_valid(child) or not (child is Node2D):
				continue
			if (not found_player) and _is_player(child):
				found_player = true
				packet["player"] = _serialize_player(child, scene)
			elif _is_enemy(child):
				enemies.append(_serialize_enemy(child))
		packet["enemies"] = enemies

	var proj_node = scene.get_node_or_null("EnemyProjectiles")
	if proj_node != null:
		var projs := []
		for p in proj_node.get_children():
			if not is_instance_valid(p) or not (p is Node2D):
				continue
			var vel: Vector2 = _read_velocity(p)
			projs.append({
				"x": float(p.global_position.x),
				"y": float(p.global_position.y),
				"vx": float(vel.x),
				"vy": float(vel.y)
			})
		packet["projectiles"] = projs

	var births_node = scene.get_node_or_null("Births")
	var spawns := []
	if births_node != null:
		for b in births_node.get_children():
			if not is_instance_valid(b) or not (b is Node2D):
				continue
			var ttl := 0.5
			var t = b.get_node_or_null("Timer")
			if t != null and "time_left" in t:
				ttl = float(t.time_left)
			spawns.append({
				"x": float(b.global_position.x),
				"y": float(b.global_position.y),
				"ttl": ttl,
				"kind": "spawn"
			})
	# Also export ground hazards (FirePuddles) into spawns so PPO's 177-dim radar sees & dodges them!
	var puddles_node = scene.get_node_or_null("FirePuddles")
	if puddles_node != null:
		for fp in puddles_node.get_children():
			if not is_instance_valid(fp) or not (fp is Node2D) or not fp.visible:
				continue
			spawns.append({
				"x": float(fp.global_position.x),
				"y": float(fp.global_position.y),
				"ttl": 0.1,
				"kind": "puddle"
			})
	packet["spawns"] = spawns

	var pickups := []
	var mat_node = scene.get_node_or_null("Materials")
	if mat_node != null:
		for m in mat_node.get_children():
			if not is_instance_valid(m) or not (m is Node2D):
				continue
			var val = m.get("value")
			pickups.append({
				"x": float(m.global_position.x),
				"y": float(m.global_position.y),
				"kind": "material",
				"value": int(val) if val != null else 1
			})
	var cons_node = scene.get_node_or_null("Consumables")
	if cons_node != null:
		for c in cons_node.get_children():
			if not is_instance_valid(c) or not (c is Node2D):
				continue
			var cname: String = str(c.name).to_lower()
			var kind: String = "crate" if ("crate" in cname or "box" in cname) else "fruit"
			pickups.append({
				"x": float(c.global_position.x),
				"y": float(c.global_position.y),
				"kind": kind,
				"value": 1
			})
	packet["pickups"] = pickups

	return packet


func _is_player(node: Node) -> bool:
	if node.is_in_group("player") or node.is_in_group("players"):
		return true
	return "player" in str(node.name).to_lower()


func _is_enemy(node: Node) -> bool:
	if node.is_in_group("enemies") or node.is_in_group("enemy"):
		return true
	var n: String = str(node.name).to_lower()
	if "tree" in n or "turret" in n or "structure" in n or "player" in n:
		return false
	return true


func _read_velocity(node: Node) -> Vector2:
	for prop in ["_current_movement", "velocity", "linear_velocity", "_velocity", "direction"]:
		var v = node.get(prop)
		if v is Vector2:
			return v
	return Vector2.ZERO


func _serialize_player(p: Node2D, scene: Node) -> Dictionary:
	var vel: Vector2 = _read_velocity(p)
	var hp := 0.0
	var max_hp := 1.0
	var speed := 300.0
	var materials := 0

	var cs = p.get("current_stats")
	if cs != null:
		var h = cs.get("health")
		if h != null:
			hp = float(h)
		var s = cs.get("speed")
		if s != null:
			speed = float(s)
	var ms = p.get("max_stats")
	if ms != null:
		var mh = ms.get("health")
		if mh != null and float(mh) > 0.0:
			max_hp = float(mh)
	if hp == 0.0:
		var life_label = scene.get_node_or_null("UI/HUD/LifeContainerP1/UILifeBarP1/MarginContainer/LifeLabel")
		if life_label != null and "text" in life_label:
			var parts: PoolStringArray = str(life_label.text).split("/")
			if parts.size() == 2:
				hp = float(parts[0].strip_edges())
				max_hp = max(1.0, float(parts[1].strip_edges()))

	var gold_node = scene.get_node_or_null("UI/HUD/LifeContainerP1/UIGoldP1")
	if gold_node != null:
		var g = gold_node.get("gold")
		if g != null:
			materials = int(g)

	return {
		"x": float(p.global_position.x),
		"y": float(p.global_position.y),
		"vx": float(vel.x),
		"vy": float(vel.y),
		"hp": hp,
		"max_hp": max(1.0, max_hp),
		"speed": speed,
		"materials": materials
	}


func _serialize_enemy(e: Node2D) -> Dictionary:
	var vel: Vector2 = _read_velocity(e)
	var hp := 1.0
	var max_hp := 1.0
	var dmg := 1.0
	var proj_dmg := 0.0
	var spd := 0.0
	var cs = e.get("current_stats")
	if cs != null:
		var h = cs.get("health")
		if h != null:
			hp = float(h)
		var d = cs.get("damage")
		if d != null:
			dmg = float(d)
		var s = cs.get("speed")
		if s != null:
			spd = float(s)
	var ms = e.get("max_stats")
	if ms != null:
		var mh = ms.get("health")
		if mh != null and float(mh) > 0.0:
			max_hp = float(mh)
		else:
			max_hp = hp
		if dmg <= 1.0:
			var md = ms.get("damage")
			if md != null and float(md) > 0.0:
				dmg = float(md)
		if spd <= 0.0:
			var msp = ms.get("speed")
			if msp != null and float(msp) > 0.0:
				spd = float(msp)
	else:
		max_hp = hp
	var st = e.get("stats")
	if st != null:
		var pd = st.get("projectile_damage")
		if pd != null and float(pd) > 0.0:
			proj_dmg = float(pd)
		if dmg <= 1.0:
			var bd = st.get("base_damage")
			if bd != null and float(bd) > 0.0:
				dmg = float(bd)
	var fpath: String = str(e.filename)
	var etype: String = ""
	if fpath != "":
		etype = fpath.get_file().get_basename()
	if etype == "" and st != null:
		var srp = st.get("resource_path")
		if srp != null and str(srp) != "":
			etype = str(srp).get_file().get_basename()
	if etype == "":
		etype = str(e.name)
	var ename_low: String = (etype + " " + fpath + " " + str(e.name)).to_lower()
	var is_elite: bool = e.is_in_group("bosses") or e.is_in_group("elites") or ("boss" in ename_low) or ("elite" in ename_low) or (max_hp >= 300.0)
	return {
		"x": float(e.global_position.x),
		"y": float(e.global_position.y),
		"vx": float(vel.x),
		"vy": float(vel.y),
		"hp": hp,
		"max_hp": max(hp, max_hp),
		"damage": dmg,
		"proj_damage": proj_dmg,
		"speed": spd,
		"is_elite": is_elite,
		"type": etype
	}


func _extract_first_int(text: String) -> int:
	var digits := ""
	for i in range(text.length()):
		var ch: String = text.substr(i, 1)
		if ch >= "0" and ch <= "9":
			digits += ch
		elif digits.length() > 0:
			break
	return int(digits) if digits.length() > 0 else 0
