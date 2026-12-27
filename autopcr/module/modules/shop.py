from abc import abstractmethod
from collections import Counter
from dataclasses import dataclass
from typing import List, Tuple

from ...model.common import ShopInfo
from ...model.custom import ItemType
from ..modulebase import *
from ..config import *
from ...core.pcrclient import pcrclient
from ...model.error import *
from ...db.database import db
from ...model.enums import *
from .sync_growth import SYNC_ANCHOR_COUNT, SYNC_EXCLUDE_UNITS_CONFIG, SyncGrowthPlanner

class shop_buyer(Module):
    def _get_count(self, name: str, key: str) -> int:
        if name not in self.buy_kind():
            return -999999
        return self.get_config(key)
    def _exp_count(self):
        return self._get_count('经验药水', 'shop_buy_exp_count_limit')
    def _equip_count(self):
        return self._get_count('装备', 'shop_buy_equip_count_limit')
    def _equip_raw_ore_count(self):
        return self._get_count('原矿', 'shop_buy_equip_raw_ore_count_limit')
    def _equip_upper_count(self):
        return self._get_count('强化石', 'shop_buy_equip_upper_count_limit')
    def _unit_memory_count(self):
        return self._get_count('记忆碎片', 'shop_buy_memory_count_limit')

    @abstractmethod
    def coin_limit(self) -> int: ...
    @abstractmethod
    def system_id(self) -> eSystemId: ...
    @abstractmethod
    def reset_count(self) -> int: ...
    @abstractmethod
    def buy_kind(self) -> List[str]: ...

    def require_equip_units_fav(self) -> bool:
        return False

    def require_equip_units_rank(self) -> str:
        return '所有'

    async def _get_shop(self, client: pcrclient):
        res = await client.get_shop_item_list()
        for shop in res.shop_list:
            if shop.system_id == self.system_id().value:
                return shop
        raise SkipError("商店未开启")

    async def do_task(self, client: pcrclient):
        lmt = self.coin_limit()
        reset_cnt = self.reset_count()

        shop_content = await self._get_shop(client)

        prev = client.data.get_shop_gold(shop_content.system_id)
        old_reset_cnt = shop_content.reset_count
        result = []

        while True:
            opt: Dict[Union[int, str], int] = {
                '所有': 1,
                '最高': db.equip_max_rank,
                '次高': db.equip_max_rank - 1,
                '次次高': db.equip_max_rank - 2,
            }
            equip_demand_gap = client.data.get_equip_demand_gap(like_unit_only=self.require_equip_units_fav(), start_rank=opt[self.require_equip_units_rank()])

            memory_demand_gap = client.data.get_memory_demand_gap()

            gold = client.data.get_shop_gold(shop_content.system_id)
            if gold < lmt:
                raise SkipError(f"商店货币{gold}不足{lmt}，将不进行购买")

            target = [
                (item.slot_id, item.price.currency_num) for item in shop_content.item_list if not item.sold and
                    (
                        (db.is_exp_upper((item.type, item.item_id)) and client.data.get_inventory((item.type, item.item_id)) < self._exp_count()) or
                        (db.is_equip_upper((item.type, item.item_id)) and client.data.get_inventory((item.type, item.item_id)) < self._equip_upper_count()) or
                        (db.is_equip_raw_ore((item.type, item.item_id)) and client.data.get_inventory((item.type, item.item_id)) < self._equip_raw_ore_count()) or
                        (db.is_equip((item.type, item.item_id)) and -equip_demand_gap[(item.type, item.item_id)] < self._equip_count()) or
                        (db.is_unit_memory((item.type, item.item_id)) and -memory_demand_gap[(item.type, item.item_id)] < self._unit_memory_count())
                    )
            ]

            if len(target) == 0 and all(-it >= self._equip_count() for it in equip_demand_gap.values()):
                self._log(f'商店物品全部盈余，停止购买')
                break

            slots_to_buy = [item[0] for item in target]
            cost_gold = sum([item[1] for item in target])

            if cost_gold > gold: # 货币不足
                self._log(f"商店货币{gold}不足购买需求的{cost_gold}，停止购买")
                break
            
            if slots_to_buy:
                res = await client.shop_buy_item(shop_content.system_id, slots_to_buy)
                gold -= cost_gold
                result.extend(res.purchase_list)
            # else: # 无商品购买还需要重置吗
            #     break

            if shop_content.reset_count >= reset_cnt:
                self._log(f"商店已重置{shop_content.reset_count}次，停止购买")
                break
            
            if gold < shop_content.reset_cost:
                self._log(f"商店货币{gold}不足重置{shop_content.reset_cost}，停止购买")
                break
            await client.shop_reset(shop_content.system_id)
            shop_content = await self._get_shop(client)

        cost_gold = prev - client.data.get_shop_gold(shop_content.system_id)
        if cost_gold == 0:
            raise SkipError("无对应商品购买")
        else:
            self._log(f"花费了{cost_gold}货币，重置了{shop_content.reset_count - old_reset_cnt}次，购买了:")
            msg = await client.serialize_reward_summary(result)
            self._log(msg)

@singlechoice('shop_buy_exp_count_limit', "经验药水储备", 999000, [1000, 10000, 100000, 500000, 999000])
@singlechoice('shop_buy_equip_upper_count_limit', "强化石储备", 999000, [1000, 10000, 100000, 500000, 999000])
@singlechoice('normal_shop_buy_coin_limit', "货币阈值", 5000000, [0, 5000000, 10000000, 20000000])
@inttype('normal_shop_reset_count', "重置次数(<=20)", 0, [i for i in range(21)])
@multichoice("normal_shop_buy_kind", "购买种类", ['经验药水', '强化石'], ['经验药水', '强化石'])
@description('')
@name('通用商店购买')
@default(False)
class normal_shop(shop_buyer):
    def coin_limit(self) -> int: return self.get_config('normal_shop_buy_coin_limit')
    def system_id(self) -> eSystemId: return eSystemId.NORMAL_SHOP
    def reset_count(self) -> int: return self.get_config('normal_shop_reset_count')
    def buy_kind(self) -> List[str]: return self.get_config('normal_shop_buy_kind')

@singlechoice('limit_shop_buy_coin_limit', "货币阈值", 5000000, [0, 5000000, 10000000, 20000000])
@multichoice("limit_shop_buy_kind", "购买种类", ['经验药水', '装备', '原矿'], ['经验药水', '装备', '原矿'])
@description('此项购买不使用最大值')
@name('限定商店购买')
@default(False)
class limit_shop(shop_buyer):
    def _exp_count(self): return 999000 if "经验药水" in self.get_config('limit_shop_buy_kind') else 0
    def _equip_count(self): return 999000 if "装备" in self.get_config('limit_shop_buy_kind') else -999000
    def _equip_raw_ore_count(self): return 999000 if "原矿" in self.get_config('limit_shop_buy_kind') else 0
    def coin_limit(self) -> int: return self.get_config('limit_shop_buy_coin_limit')
    def system_id(self) -> eSystemId: return eSystemId.LIMITED_SHOP
    def reset_count(self) -> int: return 0
    def buy_kind(self) -> List[str]: return self.get_config('limit_shop_buy_kind')

@singlechoice('underground_shop_buy_memory_count_limit', "记忆碎片盈余值", 0, [0, 10, 20, 120, 270, 9900])
@singlechoice('underground_shop_buy_equip_count_limit', "装备盈余值", 0, [0, 20, 50, 100, 200, 500, 9900])
@singlechoice('underground_shop_buy_coin_limit', "货币阈值", 10000, [0, 10000, 50000, 100000, 200000])
@singlechoice("underground_shop_buy_equip_consider_unit_rank", "角色起始品级", "所有", ["所有", "最高", "次高", "次次高"])
@booltype("underground_shop_buy_equip_consider_unit_fav", "收藏角色", False) 
@inttype('underground_shop_reset_count', "重置次数(<=200)", 0, [i for i in range(201)])
@multichoice("underground_shop_buy_kind", "购买种类", ['记忆碎片', '装备'], ['记忆碎片', '装备'])
@name('地下城商店购买')
@description('根据需求购买装备和记忆碎片，可设置需求角色的品级和收藏角色')
@default(False)
class underground_shop(shop_buyer):
    def _equip_count(self):
        return self._get_count('装备', 'underground_shop_buy_equip_count_limit')
    def _unit_memory_count(self):
        return self._get_count('记忆碎片', 'underground_shop_buy_memory_count_limit')
    def coin_limit(self) -> int: return self.get_config('underground_shop_buy_coin_limit')
    def system_id(self) -> eSystemId: return eSystemId.EXPEDITION_SHOP
    def reset_count(self) -> int: return self.get_config('underground_shop_reset_count')
    def buy_kind(self) -> List[str]: return self.get_config('underground_shop_buy_kind')
    def require_equip_units_fav(self) -> bool: return self.get_config('underground_shop_buy_equip_consider_unit_fav')
    def require_equip_units_rank(self) -> str: return self.get_config('underground_shop_buy_equip_consider_unit_rank')


@dataclass
class SyncGrowthEquipGroup:
    items: Tuple[ItemType, ...]
    target_count: int


def next_rank_piece(ranks, rank, slot):
    """Prefer released rows. Infer only already craftable old pieces, never a new ID."""
    def equip(r, s):
        return getattr(ranks.get(r), f'equip_slot_{s}', 0) or 0

    known = equip(rank + 1, slot)
    if known not in (0, 999999):
        return known, False
    # Accept a carry-over only if the same character did it twice in succession.
    for source in (slot - 1, 2, 5, 3):
        candidate = equip(rank, source)
        if candidate in (0, 999999) or candidate not in db.equip_data:
            continue
        if all(equip(r, slot) not in (0, 999999) and equip(r, slot) == equip(r - 1, source)
               for r in (rank, rank - 1)):
            return candidate, True
    return None, False


def next_rank_demand(unit_ids, rank, stock):
    demand = Counter()
    inferred = Counter()
    for slot in (6, 4):
        candidates = []
        for uid in unit_ids:
            equip, prediction = next_rank_piece(db.unit_promotion.get(uid, {}), rank, slot)
            if not equip or equip not in db.equip_data:
                continue
            recipe, _ = db.craft_equip(Counter({(eInventoryType.Equip, equip): 1}))
            if recipe and all(db.is_equip(token) for token in recipe):
                candidates.append((uid, recipe, prediction))
        if len(candidates) < SYNC_ANCHOR_COUNT:
            continue
        for _ in range(SYNC_ANCHOR_COUNT):
            def priority(option):
                uid, parts, prediction = option
                return (prediction, sum(max(0, n - stock[t]) for t, n in parts.items()), uid)
            best = min(candidates, key=priority)
            candidates.remove(best)
            _, recipe, prediction = best
            demand += recipe
            if prediction:
                inferred += recipe
            stock -= recipe
    return demand, inferred


class sync_growth_shop_buyer(shop_buyer):
    daily_limit = 0
    include_future = False
    def _unit_memory_count(self):
        return -999999

    def _get_sync_growth_equip_targets(self, client: pcrclient) -> List[SyncGrowthEquipGroup]:
        planner = SyncGrowthPlanner(client)
        excluded = {int(uid) for uid in self._get_raw_config(SYNC_EXCLUDE_UNITS_CONFIG, []) or []}
        planner.use_raw_ore = self._get_raw_config('sync_growth_use_raw_ore', True)
        planner.excluded = excluded
        start = planner._current_sync_state()
        target = planner._auto_target_state()
        demand = Counter()
        for step in planner._plan_steps(start, target):
            demand += step.latest_consumption
        if self.include_future:
            stock = Counter({token: n for token, n in client.data.inventory.items() if n}) - demand
            future, predicted = next_rank_demand(planner._candidate_unit_ids(), target.rank, stock)
            demand += future
            self._log(f'R{target.rank + 1} 右下/右中备装：数据库{sum((future - predicted).values())}片，历史预测{sum(predicted.values())}片')
        return [SyncGrowthEquipGroup((token,), count) for token, count in demand.items()
                if db.is_equip(token) and not db.is_equip_raw_ore(token)]

    def _get_group_inventory(self, client: pcrclient, group: SyncGrowthEquipGroup) -> int:
        return sum(client.data.get_inventory(item) for item in group.items)

    def _log_sync_growth_targets(self, equip_groups: List[SyncGrowthEquipGroup], client: pcrclient):
        if not equip_groups:
            return
        for idx, group in enumerate(equip_groups, start=1):
            current = self._get_group_inventory(client, group)
            if current >= group.target_count:
                continue
            names = "，".join(
                f"{db.get_inventory_name_san(item)}{client.data.get_inventory(item)}"
                for item in group.items
            )
            self._log(
                f"同步器候选购装{idx}：{names}；合计{current}/{group.target_count}，缺口{group.target_count - current}"
            )

    async def do_task(self, client: pcrclient):
        lmt = self.coin_limit()
        reset_cnt = self.reset_count()

        budget = self.daily_limit
        if budget:
            day = db.get_today_start_time().date().isoformat()
            record = self.find_cache('daily_packs') or {}
            used = record.get('packs', 0) if record.get('day') == day else 0
            budget -= used
            if budget <= 0:
                raise SkipError('今天的备装额度已用完')
        shop_content = await self._get_shop(client)

        prev = client.data.get_shop_gold(shop_content.system_id)
        old_reset_cnt = shop_content.reset_count
        result = []
        equip_groups = self._get_sync_growth_equip_targets(client)
        self._log_sync_growth_targets(equip_groups, client)

        while True:
            gold = client.data.get_shop_gold(shop_content.system_id)
            if gold < lmt:
                raise SkipError(f"商店货币{gold}不足{lmt}，将不进行购买")

            gaps = [group.target_count - self._get_group_inventory(client, group) for group in equip_groups]
            target = []
            available = gold - lmt
            for item in shop_content.item_list:
                if budget and len(target) >= budget:
                    break
                token = (item.type, item.item_id)
                if item.sold or not db.is_equip(token):
                    continue
                matching = [i for i, group in enumerate(equip_groups) if token in group.items and gaps[i] > 0]
                if matching and item.price and 0 < (item.price.currency_num or 0) <= available:
                    available -= item.price.currency_num
                    target.append((item.slot_id, item.price.currency_num))
                    for index in matching:
                        gaps[index] -= item.num or 1

            if len(target) == 0 and all(
                self._get_group_inventory(client, group) >= group.target_count
                for group in equip_groups
            ):
                self._log('当前已无同步器缺口装备需求，停止购买')
                break

            slots_to_buy = [item[0] for item in target]
            cost_gold = sum(item[1] for item in target)

            if slots_to_buy:
                if budget:
                    # Reserve before the request: an ambiguous timeout must not double-spend.
                    self.save_cache('daily_packs', {'day': day, 'packs': used + len(slots_to_buy)})
                res = await client.shop_buy_item(shop_content.system_id, slots_to_buy)
                gold -= cost_gold
                result.extend(res.purchase_list)
                if all(self._get_group_inventory(client, group) >= group.target_count for group in equip_groups):
                    self._log('同步器装备已补齐，停止重置')
                    break

            if budget or shop_content.reset_count >= reset_cnt:
                break
            if gold - lmt < shop_content.reset_cost:
                self._log('重置将低于货币保留量，停止购买')
                break
            old_count = shop_content.reset_count
            await client.shop_reset(shop_content.system_id)
            shop_content = await self._get_shop(client)
            if shop_content.reset_count <= old_count:
                raise AbortError('重置次数未变化，停止购买')

        cost_gold = prev - client.data.get_shop_gold(shop_content.system_id)
        if cost_gold == 0:
            raise SkipError("无对应商品购买")
        else:
            self._log(f"花费了{cost_gold}货币，重置了{shop_content.reset_count - old_reset_cnt}次，购买了")
            msg = await client.serialize_reward_summary(result)
            self._log(msg)


@name('同步器每日备装')
@description('默认关闭。先补当前锚点缺口，再备下个Rank右下、右中老件；缺数据按连续两阶规律预测。每日限购，不重置。')
@inttype('sync_stock_packs', '每日最多购买组数', 2, list(range(1, 11)))
@singlechoice('sync_stock_keep', '地下城币保留', 10000, [0, 10000, 50000, 100000, 200000])
@default(False)
class sync_growth_stock(sync_growth_shop_buyer):
    include_future = True

    @property
    def daily_limit(self): return self.get_config('sync_stock_packs')
    def coin_limit(self): return self.get_config('sync_stock_keep')
    def system_id(self): return eSystemId.EXPEDITION_SHOP
    def reset_count(self): return 0
    def buy_kind(self): return ['装备']


@singlechoice('sync_growth_underground_shop_buy_coin_limit', "货币阈值", 10000, [0, 10000, 50000, 100000, 200000])
@inttype('sync_growth_underground_shop_reset_count', "重置次数(<=200)", 0, [i for i in range(201)])
@name('同步器地下城购装')
@description('手动突击：按当前可达终点的真实分件缺口购买，保留地下城币，按上限重置；不买预测件')
@default(False)
class sync_growth_underground_shop(sync_growth_shop_buyer):
    def coin_limit(self) -> int: return self.get_config('sync_growth_underground_shop_buy_coin_limit')
    def system_id(self) -> eSystemId: return eSystemId.EXPEDITION_SHOP
    def reset_count(self) -> int: return self.get_config('sync_growth_underground_shop_reset_count')
    def buy_kind(self) -> List[str]: return ['装备']

@singlechoice('jjc_shop_buy_memory_count_limit', "记忆碎片盈余值", 0, [0, 10, 20, 120, 270, 9900])
@singlechoice('jjc_shop_buy_equip_count_limit', "装备盈余值", 0, [0, 20, 50, 100, 200, 500, 9900])
@singlechoice('jjc_shop_buy_coin_limit', "货币阈值", 10000, [0, 10000, 50000, 100000, 200000])
@singlechoice("jjc_shop_buy_equip_consider_unit_rank", "角色起始品级", "所有", ["所有", "最高", "次高", "次次高"])
@booltype("jjc_shop_buy_equip_consider_unit_fav", "收藏角色", False) 
@inttype('jjc_shop_reset_count', "重置次数(<=20)", 0, [i for i in range(21)])
@multichoice("jjc_shop_buy_kind", "购买种类", ['记忆碎片', '装备'], ['记忆碎片', '装备'])
@name('jjc商店购买')
@description('根据需求购买装备和记忆碎片，可设置需求角色的品级和收藏角色')
@default(False)
class jjc_shop(shop_buyer):
    def _equip_count(self):
        return self._get_count('装备', 'jjc_shop_buy_equip_count_limit')
    def _unit_memory_count(self):
        return self._get_count('记忆碎片', 'jjc_shop_buy_memory_count_limit')
    def coin_limit(self) -> int: return self.get_config('jjc_shop_buy_coin_limit')
    def system_id(self) -> eSystemId: return eSystemId.ARENA_SHOP
    def reset_count(self) -> int: return self.get_config('jjc_shop_reset_count')
    def buy_kind(self) -> List[str]: return self.get_config('jjc_shop_buy_kind')
    def require_equip_units_fav(self) -> bool: return self.get_config('jjc_shop_buy_equip_consider_unit_fav')
    def require_equip_units_rank(self) -> str: return self.get_config('jjc_shop_buy_equip_consider_unit_rank')

@singlechoice('pjjc_shop_buy_memory_count_limit', "记忆碎片盈余值", 0, [0, 10, 20, 120, 270, 9900])
@singlechoice('pjjc_shop_buy_equip_count_limit', "装备盈余值", 0, [0, 20, 50, 100, 200, 500, 9900])
@singlechoice('pjjc_shop_buy_coin_limit', "货币阈值", 10000, [0, 10000, 50000, 100000, 200000])
@singlechoice("pjjc_shop_buy_equip_consider_unit_rank", "角色起始品级", "所有", ["所有", "最高", "次高", "次次高"])
@booltype("pjjc_shop_buy_equip_consider_unit_fav", "收藏角色", False) 
@inttype('pjjc_shop_reset_count', "重置次数(<=20)", 0, [i for i in range(21)])
@multichoice("pjjc_shop_buy_kind", "购买种类", ['记忆碎片', '装备'], ['记忆碎片', '装备'])
@name('pjjc商店购买')
@description('根据需求购买装备和记忆碎片，可设置需求角色的品级和收藏角色')
@default(False)
class pjjc_shop(shop_buyer):
    def _equip_count(self):
        return self._get_count('装备', 'pjjc_shop_buy_equip_count_limit')
    def _unit_memory_count(self):
        return self._get_count('记忆碎片', 'pjjc_shop_buy_memory_count_limit')
    def coin_limit(self) -> int: return self.get_config('pjjc_shop_buy_coin_limit')
    def system_id(self) -> eSystemId: return eSystemId.GRAND_ARENA_SHOP
    def reset_count(self) -> int: return self.get_config('pjjc_shop_reset_count')
    def buy_kind(self) -> List[str]: return self.get_config('pjjc_shop_buy_kind')
    def require_equip_units_fav(self) -> bool: return self.get_config('pjjc_shop_buy_equip_consider_unit_fav')
    def require_equip_units_rank(self) -> str: return self.get_config('pjjc_shop_buy_equip_consider_unit_rank')


@singlechoice('clanbattle_shop_buy_memory_count_limit', "记忆碎片盈余值", 0, [0, 10, 20, 120, 270, 9900])
@singlechoice('clanbattle_shop_buy_equip_count_limit', "装备盈余值", 0, [0, 20, 50, 100, 200, 500, 9900])
@singlechoice('clanbattle_shop_buy_coin_limit', "货币阈值", 10000, [0, 10000, 50000, 100000, 200000])
@singlechoice("clanbattle_shop_buy_equip_consider_unit_rank", "角色起始品级", "所有", ["所有", "最高", "次高", "次次高"])
@booltype("clanbattle_shop_buy_equip_consider_unit_fav", "收藏角色", False) 
@inttype('clanbattle_shop_reset_count', "重置次数(<=20)", 0, [i for i in range(21)])
@multichoice("clanbattle_shop_buy_kind", "购买种类", ['记忆碎片'], ['记忆碎片', '装备'])
@name('会战商店购买')
@description('根据需求购买装备和记忆碎片，可设置需求角色的品级和收藏角色')
@default(False)
class clanbattle_shop(shop_buyer):
    def _equip_count(self):
        return self._get_count('装备', 'clanbattle_shop_buy_equip_count_limit')
    def _unit_memory_count(self):
        return self._get_count('记忆碎片', 'clanbattle_shop_buy_memory_count_limit')
    def coin_limit(self) -> int: return self.get_config('clanbattle_shop_buy_coin_limit')
    def system_id(self) -> eSystemId: return eSystemId.CLAN_BATTLE_SHOP
    def reset_count(self) -> int: return self.get_config('clanbattle_shop_reset_count')
    def buy_kind(self) -> List[str]: return self.get_config('clanbattle_shop_buy_kind')
    def require_equip_units_fav(self) -> bool: return self.get_config('clanbattle_shop_buy_equip_consider_unit_fav')
    def require_equip_units_rank(self) -> str: return self.get_config('clanbattle_shop_buy_equip_consider_unit_rank')


class master_shop_buyer(Module):
    @abstractmethod
    def get_buy_items(self, shop: ShopInfo, client: pcrclient) -> List: ...

    async def do_task(self, client: pcrclient):
        shop_id = eSystemId.COUNTER_STOP_SHOP
        shops = {shop.system_id: shop for shop in (await client.get_shop_item_list()).shop_list}

        master_shop = shops.get(shop_id, None)
        if not master_shop:
            raise SkipError("大师店未开启")

        items = self.get_buy_items(master_shop, client)
        cost = sum((item.stock_count - item.purchase_count) * item.price.currency_num for item in items)
        golds = client.data.get_shop_gold(shop_id)
        if cost > golds:
            raise AbortError(f"大师币不足{golds}<{cost}")

        buy = Counter({item.slot_id: item.stock_count - item.purchase_count
            for item in items
        })

        ret = await client.shop_buy_bulk(shop_id, buy)
        msg = await client.serlize_reward(ret.purchase_list)
        self._log(f"花费{cost}大师币购买了:\n{msg}")

@singlechoice('master_shop_buy_memory_count_limit', "记忆碎片盈余值", 0, [0, 10, 20, 40, 120])
@LimitUnitListConfig('master_shop_buy_memory_ids', "记忆碎片")
@description('购买大师币商店的指定记忆碎片，直到碎片盈余超过阈值')
@name('记忆碎片购买')
@default(False)
class master_shop(master_shop_buyer):
    def get_buy_items(self, shop: ShopInfo, client: pcrclient) -> List:
        master_memory_ids = self.get_config('master_shop_buy_memory_ids')
        target_memory = set(db.unit_to_memory[i] for i in master_memory_ids)
        memory_demand_gap = client.data.get_memory_demand_gap()
        master_shop_buy_memory_count_limit = self.get_config('master_shop_buy_memory_count_limit')
        target_memory = {item_id for item_id in target_memory if -memory_demand_gap
            [(eInventoryType.Item, item_id)] < master_shop_buy_memory_count_limit}
        if not target_memory:
            raise SkipError("指定记忆碎片盈余值均满足")
        items = [item for item in shop.item_list if item.item_id in target_memory and
            not item.sold]
        if not items:
            raise SkipError("需购买的碎片已售罄")
        return items

@description('购买大师币商店里的属性材料')
@name('属性材料购买')
@default(True)
class master_shop_talent(master_shop_buyer):
    def get_buy_items(self, shop: ShopInfo, client: pcrclient) -> List:
        items = [item for item in shop.item_list if db.is_talent_material((item.type, item.item_id)) and not item.sold]
        if not items:
            raise SkipError("属性材料已售罄")
        return items


@description('购买探险商店中的白金扭蛋券购买')
@name('探险商店购买')
@default(True)
class travel_shop(Module):
    async def do_task(self, client: pcrclient):
        shop = await client.profile_picture_frame_shop_index()
        ticket = next((item for item in (shop.period_lineup_list or [])
                       if (item.reward_type, item.reward_id) == db.gacha_single_ticket), None)
        if not ticket or ticket.sold:
            raise SkipError('白金扭蛋券已售罄')

        stock_count = ticket.stock_count or 0
        purchase_count = ticket.purchase_count or 0
        coin = client.data.get_inventory((eInventoryType.Item, shop.currency_item_id)) or 0
        remaining_count = max(0, stock_count - purchase_count)
        buy_count = min(remaining_count, coin // ticket.price)
        if buy_count <= 0:
            raise SkipError(f'探险币{coin}不足购买一张白金扭蛋券所需的{ticket.price}')

        res = await client.profile_picture_frame_shop_buy(1, ticket.slot_id, buy_count)
        msg = await client.serialize_reward_summary(res.purchase_list)
        self._log(f'购买了{buy_count}张白金扭蛋券:\n{msg}')
