from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from ...core.pcrclient import pcrclient
from ...db.database import db
from ...db.models import GrowthParameterUnique
from ...model.common import InventoryInfoPost, ShopItem
from ...model.enums import eInventoryType, eSystemId
from ...model.error import AbortError
from ..config import booltype, inttype, unitlist
from .sync_growth import SyncGrowthController
from ..modulebase import default, description, name
from .unit import UnitController
from ...util.upgrade_cost import shop_price_tiers


EXCEED_ALREADY = "already"
EXCEED_SPECIFIC_RING = "specific_ring"
EXCEED_GENERAL_RING = "general_ring"
EXCEED_MEMORY = "memory"
EXCEED_WAIT = "wait"


@dataclass(frozen=True)
class StarExceedUnitInput:
    unit_id: int
    current_rarity: int
    memory_inventory: int
    star_memory_cost: int
    farmable: bool
    can_purchase_memory: bool
    star_supported: bool = True
    exceeded: bool = False
    exceed_available: bool = True
    exceed_memory_cost: int = 0
    specific_ring_id: int = 0


@dataclass
class StarExceedPlan:
    source: StarExceedUnitInput
    target_rarity: int
    star_memory_use: int = 0
    star_memory_buy: int = 0
    exceed_method: str = EXCEED_WAIT
    exceed_ring_id: int = 0
    exceed_memory_use: int = 0
    exceed_memory_buy: int = 0
    unique1_memory_buy: int = 0
    memory_after: int = 0
    will_exceed: bool = False
    notes: List[str] = field(default_factory=list)

    @property
    def unit_id(self) -> int:
        return self.source.unit_id

    @property
    def memory_purchase(self) -> int:
        return (
            self.star_memory_buy
            + self.exceed_memory_buy
            + self.unique1_memory_buy
        )


@dataclass
class StarExceedPlanningResult:
    units: List[StarExceedPlan]
    ring_use: Counter
    general_ring_id: int
    general_ring_inventory: int
    general_ring_keep: int

    @property
    def general_ring_use(self) -> int:
        return self.ring_use.get(self.general_ring_id, 0)

    @property
    def specific_ring_use(self) -> int:
        return sum(
            count for ring_id, count in self.ring_use.items()
            if ring_id != self.general_ring_id
        )


def plan_star_and_exceed(
    units: Sequence[StarExceedUnitInput],
    ring_inventory: Mapping[int, int],
    general_ring_id: int,
    general_ring_keep: int,
    *, buy_farmable: bool = False,
) -> StarExceedPlanningResult:
    """Plan star and exceed upgrades without mutating account state."""
    plans: List[StarExceedPlan] = []

    for source in sorted(units, key=lambda item: item.unit_id):
        memory = max(0, source.memory_inventory)
        plan = StarExceedPlan(
            source=source,
            target_rarity=source.current_rarity,
            memory_after=memory,
        )

        if source.current_rarity < 5:
            if not source.star_supported:
                plan.notes.append("缺少升五星主数据")
            elif memory >= source.star_memory_cost:
                plan.star_memory_use = source.star_memory_cost
                memory -= source.star_memory_cost
                plan.target_rarity = 5
            elif (buy_farmable or not source.farmable) and source.can_purchase_memory:
                plan.star_memory_use = memory
                plan.star_memory_buy = source.star_memory_cost - memory
                memory = 0
                plan.target_rarity = 5
            elif source.farmable:
                plan.notes.append(
                    f"升至5星还缺{source.star_memory_cost - memory}片，等待地图刷取"
                )
            else:
                plan.notes.append(
                    f"升至5星还缺{source.star_memory_cost - memory}片，女神商店不可购买"
                )

        plan.memory_after = memory
        if source.exceeded:
            plan.exceed_method = EXCEED_ALREADY
            plan.will_exceed = True
        elif plan.target_rarity < 5:
            plan.notes.append("未到5星，暂不突破")
        elif not source.exceed_available or source.exceed_memory_cost <= 0:
            plan.notes.append("角色突破尚未开放")

        plans.append(plan)

    rings_left = Counter({ring_id: max(0, count) for ring_id, count in ring_inventory.items()})
    ring_use: Counter = Counter()
    candidates: List[StarExceedPlan] = []

    for plan in plans:
        source = plan.source
        if (
            plan.will_exceed
            or plan.target_rarity < 5
            or not source.exceed_available
            or source.exceed_memory_cost <= 0
        ):
            continue

        ring_id = source.specific_ring_id
        if ring_id and ring_id != general_ring_id and rings_left[ring_id] > 0:
            rings_left[ring_id] -= 1
            ring_use[ring_id] += 1
            plan.exceed_method = EXCEED_SPECIFIC_RING
            plan.exceed_ring_id = ring_id
            plan.will_exceed = True
        else:
            candidates.append(plan)

    expendable_general_rings = max(
        0, rings_left.get(general_ring_id, 0) - max(0, general_ring_keep)
    )
    candidates.sort(
        key=lambda plan: (
            -plan.source.exceed_memory_cost,
            plan.source.farmable,
            plan.unit_id,
        )
    )

    for plan in candidates:
        if expendable_general_rings <= 0:
            break
        expendable_general_rings -= 1
        rings_left[general_ring_id] -= 1
        ring_use[general_ring_id] += 1
        plan.exceed_method = EXCEED_GENERAL_RING
        plan.exceed_ring_id = general_ring_id
        plan.will_exceed = True

    for plan in candidates:
        if plan.will_exceed:
            continue

        source = plan.source
        demand = source.exceed_memory_cost
        if demand >= 120:
            plan.exceed_method = EXCEED_WAIT
            plan.notes.append(f"突破需要{demand}片，仅使用戒指，当前无可用戒指")
            continue

        if plan.memory_after >= demand:
            plan.exceed_method = EXCEED_MEMORY
            plan.exceed_memory_use = demand
            plan.memory_after -= demand
            plan.will_exceed = True
        elif (buy_farmable or not source.farmable) and source.can_purchase_memory:
            plan.exceed_method = EXCEED_MEMORY
            plan.exceed_memory_use = plan.memory_after
            plan.exceed_memory_buy = demand - plan.memory_after
            plan.memory_after = 0
            plan.will_exceed = True
        elif source.farmable:
            plan.exceed_method = EXCEED_WAIT
            plan.notes.append(
                f"突破还缺{demand - plan.memory_after}片，等待地图刷取"
            )
        else:
            plan.exceed_method = EXCEED_WAIT
            plan.notes.append(
                f"突破还缺{demand - plan.memory_after}片，女神商店不可购买"
            )

    return StarExceedPlanningResult(
        units=plans,
        ring_use=ring_use,
        general_ring_id=general_ring_id,
        general_ring_inventory=max(0, ring_inventory.get(general_ring_id, 0)),
        general_ring_keep=max(0, general_ring_keep),
    )


@dataclass(frozen=True)
class Unique1Stage:
    target_rank: int
    target_level: int
    heart_cost: int
    memory_cost: int


@dataclass(frozen=True)
class Unique1UnitInput:
    unit_id: int
    eligible: bool
    current_rank: int
    current_level: int
    current_rank_max_level: int
    max_level: int
    memory_inventory: int
    stages: Tuple[Unique1Stage, ...]
    wait_reason: str = ""


@dataclass(frozen=True)
class Unique1Allocation:
    stage: Unique1Stage
    phase: str


@dataclass
class Unique1UnitPlan:
    source: Unique1UnitInput
    target_rank: int
    target_level: int
    memory_remaining: int
    allocations: List[Unique1Allocation] = field(default_factory=list)

    @property
    def unit_id(self) -> int:
        return self.source.unit_id

    @property
    def next_stage(self) -> Optional[Unique1Stage]:
        index = len(self.allocations)
        return self.source.stages[index] if index < len(self.source.stages) else None

    @property
    def heart_use(self) -> int:
        return sum(item.stage.heart_cost for item in self.allocations)

    @property
    def memory_use(self) -> int:
        return sum(item.stage.memory_cost for item in self.allocations)

    @property
    def full_heart_demand(self) -> int:
        return sum(stage.heart_cost for stage in self.source.stages)

    @property
    def full_memory_demand(self) -> int:
        return sum(stage.memory_cost for stage in self.source.stages)

    @property
    def memory_gap_to_max(self) -> int:
        return max(0, self.full_memory_demand - self.source.memory_inventory)

    @property
    def possible_heart_demand(self) -> int:
        memory = self.source.memory_inventory
        hearts = 0
        for stage in self.source.stages:
            if memory < stage.memory_cost:
                break
            memory -= stage.memory_cost
            hearts += stage.heart_cost
        return hearts


@dataclass
class Unique1PlanningResult:
    units: List[Unique1UnitPlan]
    heart_inventory: int
    heart_keep: int
    allocation_order: List[int]

    @property
    def heart_available(self) -> int:
        return max(0, self.heart_inventory - self.heart_keep)

    @property
    def heart_consumption(self) -> int:
        return sum(plan.heart_use for plan in self.units)

    @property
    def possible_heart_demand(self) -> int:
        return sum(
            plan.possible_heart_demand for plan in self.units
            if plan.source.eligible
        )

    @property
    def full_heart_demand(self) -> int:
        return sum(
            plan.full_heart_demand for plan in self.units
            if plan.source.eligible
        )

    @property
    def memory_gap_to_max(self) -> int:
        return sum(
            plan.memory_gap_to_max for plan in self.units
            if plan.source.eligible
        )


def plan_unique1(
    units: Sequence[Unique1UnitInput],
    heart_inventory: int,
    heart_keep: int,
    floor_level: int = 130,
) -> Unique1PlanningResult:
    """Allocate UE1 stages using the requested three-tier priority."""
    plans: List[Unique1UnitPlan] = []
    for source in sorted(units, key=lambda item: item.unit_id):
        target_level = source.current_level
        if source.eligible:
            target_level = max(
                source.current_level,
                min(source.max_level, source.current_rank_max_level),
            )
        plans.append(
            Unique1UnitPlan(
                source=source,
                target_rank=source.current_rank,
                target_level=target_level,
                memory_remaining=max(0, source.memory_inventory),
            )
        )

    hearts_left = max(0, heart_inventory - max(0, heart_keep))
    allocation_order: List[int] = []

    def allocate(plan: Unique1UnitPlan, phase: str) -> None:
        nonlocal hearts_left
        stage = plan.next_stage
        if stage is None:
            return
        hearts_left -= stage.heart_cost
        plan.memory_remaining -= stage.memory_cost
        plan.allocations.append(Unique1Allocation(stage=stage, phase=phase))
        plan.target_rank = stage.target_rank
        plan.target_level = max(
            plan.target_level,
            min(plan.source.max_level, stage.target_level),
        )
        if plan.unit_id not in allocation_order:
            allocation_order.append(plan.unit_id)

    finishers = sorted(
        (
            plan for plan in plans
            if plan.source.eligible
            and plan.full_heart_demand in (10, 20)
            and plan.full_memory_demand <= plan.memory_remaining
        ),
        key=lambda plan: (
            plan.full_heart_demand,
            -plan.target_level,
            plan.unit_id,
        ),
    )
    for plan in finishers:
        if plan.full_heart_demand > hearts_left:
            continue
        while plan.next_stage is not None:
            allocate(plan, "10/20心碎收尾")

    while True:
        candidates = []
        for plan in plans:
            stage = plan.next_stage
            floor = min(floor_level, plan.source.max_level)
            if (
                not plan.source.eligible
                or stage is None
                or plan.target_level >= floor
                or stage.memory_cost > plan.memory_remaining
                or stage.heart_cost > hearts_left
            ):
                continue
            candidates.append(plan)

        if not candidates:
            break
        selected = min(
            candidates,
            key=lambda plan: (
                plan.next_stage.target_level,
                plan.target_level,
                plan.unit_id,
            ),
        )
        allocate(selected, "平铺130级")

    while True:
        candidates = []
        for plan in plans:
            stage = plan.next_stage
            if (
                not plan.source.eligible
                or stage is None
                or stage.memory_cost > plan.memory_remaining
                or stage.heart_cost > hearts_left
            ):
                continue
            candidates.append(plan)

        if not candidates:
            break
        selected = min(
            candidates,
            key=lambda plan: (
                -plan.target_level,
                -plan.next_stage.target_level,
                plan.unit_id,
            ),
        )
        allocate(selected, "高专优先")

    return Unique1PlanningResult(
        units=plans,
        heart_inventory=max(0, heart_inventory),
        heart_keep=max(0, heart_keep),
        allocation_order=allocation_order,
    )


@dataclass(frozen=True)
class Unique1GlowBallUnitInput:
    unit_id: int
    eligible: bool
    unique1_equipped: bool
    unique1_crafted: bool
    has_growth_ball: bool
    memory_inventory: int


@dataclass(frozen=True)
class Unique1GlowBallStock:
    item_id: int
    growth_id: int
    target_level: int
    count: int


@dataclass(frozen=True)
class Unique1GlowBallAssignment:
    unit_id: int
    item_id: int
    growth_id: int
    target_level: int


@dataclass
class Unique1GlowBallPlanningResult:
    assignments: List[Unique1GlowBallAssignment]
    inventory: int
    keep: int
    candidate_count: int

    @property
    def consumption(self) -> int:
        return len(self.assignments)


def plan_unique1_glow_balls(
    units: Sequence[Unique1GlowBallUnitInput],
    stocks: Sequence[Unique1GlowBallStock],
    keep: int,
) -> Unique1GlowBallPlanningResult:
    """Allocate expendable UE1 glow balls from the lowest target level."""
    candidates = sorted(
        (
            unit for unit in units
            if unit.eligible
            and not unit.unique1_equipped
            and not unit.unique1_crafted
            and not unit.has_growth_ball
            and unit.memory_inventory < 50
        ),
        key=lambda unit: (max(0, unit.memory_inventory), unit.unit_id),
    )
    usable_stocks = sorted(
        (stock for stock in stocks if stock.count > 0),
        key=lambda stock: (stock.target_level, stock.item_id),
    )
    inventory = sum(stock.count for stock in usable_stocks)
    use_count = min(len(candidates), max(0, inventory - max(0, keep)))

    balls: List[Unique1GlowBallStock] = []
    for stock in usable_stocks:
        take = min(stock.count, use_count - len(balls))
        balls.extend([stock] * take)
        if len(balls) >= use_count:
            break

    assignments = [
        Unique1GlowBallAssignment(
            unit_id=unit.unit_id,
            item_id=stock.item_id,
            growth_id=stock.growth_id,
            target_level=stock.target_level,
        )
        for unit, stock in zip(candidates, balls)
    ]
    return Unique1GlowBallPlanningResult(
        assignments=assignments,
        inventory=inventory,
        keep=max(0, keep),
        candidate_count=len(candidates),
    )


@dataclass(frozen=True)
class ShopPriceSegment:
    quantity: int
    unit_price: int
    total_price: int


@dataclass(frozen=True)
class GoddessPurchasePlan:
    unit_id: int
    memory_id: int
    slot_id: int
    quantity: int
    star_quantity: int
    exceed_quantity: int
    unique1_quantity: int
    exchange_count: int
    segments: Tuple[ShopPriceSegment, ...]

    @property
    def total_price(self) -> int:
        return sum(segment.total_price for segment in self.segments)


def build_shop_price_segments(
    price_group: int,
    exchange_count: int,
    quantity: int,
    price_lookup: Callable[[int, int], object],
) -> Tuple[ShopPriceSegment, ...]:
    return tuple(
        ShopPriceSegment(quantity=count, unit_price=price, total_price=count * price)
        for count, price in shop_price_tiers(price_group, max(0, exchange_count), quantity, price_lookup)
    )


@dataclass(frozen=True)
class Unique2UnitPlan:
    unit_id: int
    current_level: int
    target_level: int
    pure_memory_needed: int
    pure_memory_use: Counter
    wait_reason: str = ""


@dataclass(frozen=True)
class SmartEnhanceResources:
    amulets: int
    general_rings: int
    specific_rings: int
    hearts: int
    unique1_glow_balls: int


@dataclass
class SmartEnhancePlan:
    star_exceed: StarExceedPlanningResult
    goddess_purchases: List[GoddessPurchasePlan]
    unique1_glow_balls: Unique1GlowBallPlanningResult
    unique2: List[Unique2UnitPlan]
    unique1: Unique1PlanningResult
    amulet_inventory: int
    specific_ring_inventory: int
    large_heart_inventory: int

    @property
    def resources(self) -> SmartEnhanceResources:
        return SmartEnhanceResources(
            amulets=sum(item.total_price for item in self.goddess_purchases),
            general_rings=self.star_exceed.general_ring_use,
            specific_rings=self.star_exceed.specific_ring_use,
            hearts=self.unique1.heart_consumption,
            unique1_glow_balls=self.unique1_glow_balls.consumption,
        )

    @property
    def amulet_deficit(self) -> int:
        return max(0, self.resources.amulets - self.amulet_inventory)


class EnhanceController(UnitController):
    async def _growth_limits(
        self, unit_ids: Sequence[int]
    ) -> Dict[int, Optional[GrowthParameterUnique]]:
        limits: Dict[int, Optional[GrowthParameterUnique]] = {}
        for unit_id in unit_ids:
            self.unit_id = unit_id
            limits[unit_id] = await self.is_unique_growth_unit()
        return limits

    def _unique1_glow_ball_plan(
        self,
        star_plan: StarExceedPlanningResult,
        growth_limits: Mapping[int, Optional[GrowthParameterUnique]],
    ) -> Unique1GlowBallPlanningResult:
        stocks: List[Unique1GlowBallStock] = []
        for item_id, growth_id in db.unique_equip_glow_ball_growth_id.items():
            limit = db.growth_parameter_unique.get(growth_id)
            if not limit or limit.unique_equip_strength_point_1 <= 0:
                continue
            count = self.client.data.get_inventory((eInventoryType.Item, item_id))
            if count <= 0:
                continue
            stocks.append(
                Unique1GlowBallStock(
                    item_id=item_id,
                    growth_id=growth_id,
                    target_level=db.get_unique_equip_level_from_pt(
                        1, limit.unique_equip_strength_point_1
                    ),
                    count=count,
                )
            )

        units: List[Unique1GlowBallUnitInput] = []
        for plan in star_plan.units:
            if plan.unit_id not in db.unit_unique_equip.get(1, {}):
                continue
            unit = self.client.data.unit[plan.unit_id]
            slot = unit.unique_equip_slot[0] if unit.unique_equip_slot else None
            unique1_id = db.unit_unique_equip[1][plan.unit_id].equip_id
            units.append(
                Unique1GlowBallUnitInput(
                    unit_id=plan.unit_id,
                    eligible=slot is not None and plan.target_rarity >= 5 and plan.will_exceed,
                    unique1_equipped=bool(slot and slot.is_slot),
                    unique1_crafted=self.client.data.get_inventory(
                        (eInventoryType.Equip, unique1_id)
                    ) > 0,
                    has_growth_ball=growth_limits.get(plan.unit_id) is not None,
                    memory_inventory=plan.memory_after,
                )
            )

        return plan_unique1_glow_balls(
            units,
            stocks,
            self.get_config("smart_unit_enhance_ball_keep"),
        )

    @staticmethod
    def _goddess_shop_items(shop_list) -> Dict[int, ShopItem]:
        goddess_shop = next(
            (
                shop for shop in shop_list
                if shop.system_id == eSystemId.MEMORY_PIECE_SHOP
            ),
            None,
        )
        if not goddess_shop:
            return {}
        return {
            item.item_id: item for item in goddess_shop.item_list
            if not item.sold and (item.num or 1) == 1
        }

    def _star_inputs(
        self,
        unit_ids: Sequence[int],
        shop_items: Mapping[int, ShopItem],
    ) -> Tuple[List[StarExceedUnitInput], Counter, int]:
        stage = db.exceed_level_stage.get(1)
        general_ring_id = stage.general_exceed_item_id if stage else 0
        ring_inventory: Counter = Counter()
        if general_ring_id:
            ring_inventory[general_ring_id] = self.client.data.get_inventory(
                (eInventoryType.Item, general_ring_id)
            )

        result: List[StarExceedUnitInput] = []
        for unit_id in unit_ids:
            if unit_id not in db.unit_to_memory:
                continue

            unit = self.client.data.unit[unit_id]
            memory_id = db.unit_to_memory[unit_id]
            token = (eInventoryType.Item, memory_id)
            required = db.rarity_up_required.get(unit_id, {})
            rarities = range(unit.unit_rarity + 1, 6)
            star_supported = unit.unit_rarity >= 5 or all(
                required.get(rarity, {}).get(token, 0) > 0 for rarity in rarities
            )
            star_cost = sum(
                required.get(rarity, Counter()).get(token, 0)
                for rarity in rarities
            )

            exceed = db.exceed_level_unit_required.get(unit_id)
            specific_ring_id = exceed.exceed_item_id if exceed else 0
            if specific_ring_id and specific_ring_id != general_ring_id:
                ring_inventory[specific_ring_id] = self.client.data.get_inventory(
                    (eInventoryType.Item, specific_ring_id)
                )

            farmable = token in db.memory_hard_quest or token in db.memory_shiori_quest
            result.append(
                StarExceedUnitInput(
                    unit_id=unit_id,
                    current_rarity=unit.unit_rarity,
                    memory_inventory=self.client.data.get_inventory(token),
                    star_memory_cost=star_cost,
                    farmable=farmable,
                    can_purchase_memory=memory_id in shop_items,
                    star_supported=star_supported,
                    exceeded=bool(unit.exceed_stage),
                    exceed_available=exceed is not None,
                    exceed_memory_cost=exceed.consume_num_1 if exceed else 0,
                    specific_ring_id=specific_ring_id,
                )
            )

        return result, ring_inventory, general_ring_id

    @staticmethod
    def _purchase_plans(
        star_plan: StarExceedPlanningResult,
        shop_items: Mapping[int, ShopItem],
    ) -> List[GoddessPurchasePlan]:
        purchases: List[GoddessPurchasePlan] = []
        for plan in star_plan.units:
            if plan.memory_purchase <= 0:
                continue
            memory_id = db.unit_to_memory[plan.unit_id]
            item = shop_items[memory_id]
            if not item.is_unlimited_stock and item.stock_count is not None:
                remaining = max(0, item.stock_count - (item.purchase_count or 0))
                if plan.memory_purchase > remaining:
                    raise AbortError(f"女神商店碎片{memory_id}需{plan.memory_purchase}，剩余{remaining}，未执行购买")
            exchange_count = item.exchange_count or 0
            segments = build_shop_price_segments(
                item.price_group,
                exchange_count,
                plan.memory_purchase,
                db.get_shop_item_price_info,
            )
            purchases.append(
                GoddessPurchasePlan(
                    unit_id=plan.unit_id,
                    memory_id=memory_id,
                    slot_id=item.slot_id,
                    quantity=plan.memory_purchase,
                    star_quantity=plan.star_memory_buy,
                    exceed_quantity=plan.exceed_memory_buy,
                    unique1_quantity=plan.unique1_memory_buy,
                    exchange_count=exchange_count,
                    segments=segments,
                )
            )
        return purchases

    def _unique1_inputs(
        self,
        star_plan: StarExceedPlanningResult,
        growth_limits: Mapping[int, Optional[GrowthParameterUnique]],
    ) -> List[Unique1UnitInput]:
        if 1 not in db.unique_equipment_max_level:
            return []
        max_level = db.unique_equipment_max_level[1]
        max_rank = db.get_unique_equip_rank_from_level(1, max_level)
        result: List[Unique1UnitInput] = []

        for plan in star_plan.units:
            unit_id = plan.unit_id
            if unit_id not in db.unit_unique_equip.get(1, {}):
                continue

            unit = self.client.data.unit[unit_id]
            slot = unit.unique_equip_slot[0] if unit.unique_equip_slot else None
            actual_rank = (slot.rank or 0) if slot else 0
            actual_level = (slot.enhancement_level or 0) if slot else 0
            if slot is None:
                continue
            if not slot.is_slot:
                equip_id = db.unit_unique_equip[1][unit_id].equip_id
                actual_rank = int(self.client.data.get_inventory((eInventoryType.Equip, equip_id)) > 0)
            limit = growth_limits.get(unit_id)
            free_rank = (limit.unique_equip_rank_1 or 0) if limit else 0
            free_pt = (limit.unique_equip_strength_point_1 or 0) if limit else 0
            free_level = db.get_unique_equip_level_from_pt(1, free_pt) if free_pt else 0
            effective_rank = max(actual_rank, free_rank)
            effective_level = max(actual_level, free_level)
            current_cap = (
                min(max_level, db.get_unique_equip_max_level_from_rank(1, effective_rank))
                if effective_rank > 0 else 0
            )
            memory_token = (eInventoryType.Item, db.unit_to_memory[unit_id])
            stages: List[Unique1Stage] = []
            for rank in range(effective_rank, max_rank):
                demand = db.get_unique_equip_material_demand(
                    unit_id, 1, rank, rank + 1
                )
                if not demand:
                    break
                stages.append(
                    Unique1Stage(
                        target_rank=rank + 1,
                        target_level=min(
                            max_level,
                            db.get_unique_equip_max_level_from_rank(1, rank + 1),
                        ),
                        heart_cost=demand.get(db.xinsui, 0),
                        memory_cost=demand.get(memory_token, 0),
                    )
                )

            eligible = plan.target_rarity >= 5 and plan.will_exceed
            result.append(
                Unique1UnitInput(
                    unit_id=unit_id,
                    eligible=eligible,
                    current_rank=effective_rank,
                    current_level=effective_level,
                    current_rank_max_level=current_cap,
                    max_level=max_level,
                    memory_inventory=plan.memory_after,
                    stages=tuple(stages),
                    wait_reason="" if eligible else "未达到五星并完成突破",
                )
            )
        return result

    def _plan_unique1_with_finisher_purchases(
        self,
        star_plan: StarExceedPlanningResult,
        growth_limits: Mapping[int, Optional[GrowthParameterUnique]],
        heart_inventory: int,
        heart_keep: int,
    ) -> Unique1PlanningResult:
        base_inputs = self._unique1_inputs(star_plan, growth_limits)
        star_by_unit = {item.unit_id: item for item in star_plan.units}
        proposed: Dict[int, int] = {}
        boosted_inputs: List[Unique1UnitInput] = []

        for item in base_inputs:
            star = star_by_unit[item.unit_id]
            full_heart = sum(stage.heart_cost for stage in item.stages)
            full_memory = sum(stage.memory_cost for stage in item.stages)
            shortage = max(0, full_memory - item.memory_inventory)
            can_buy_finisher = (
                item.eligible
                and full_heart in (10, 20)
                and shortage > 0
                and not star.source.farmable
                and star.source.can_purchase_memory
            )
            if can_buy_finisher:
                proposed[item.unit_id] = shortage
                item = replace(
                    item,
                    memory_inventory=item.memory_inventory + shortage,
                )
            boosted_inputs.append(item)

        simulated = plan_unique1(
            boosted_inputs,
            heart_inventory,
            heart_keep,
        )
        selected = {
            item.unit_id: proposed[item.unit_id]
            for item in simulated.units
            if item.unit_id in proposed
            and len(item.allocations) == len(item.source.stages)
        }

        for unit_id, quantity in selected.items():
            star = star_by_unit[unit_id]
            star.unique1_memory_buy = quantity
            star.memory_after += quantity

        return plan_unique1(
            self._unique1_inputs(star_plan, growth_limits),
            heart_inventory,
            heart_keep,
        )

    def _unique2_plans(
        self,
        unit_ids: Sequence[int],
        planned_unique1: Set[int],
    ) -> List[Unique2UnitPlan]:
        max_level = db.unique_equipment_max_level.get(2, 0)
        if max_level <= 0:
            return []

        inventory = Counter(self.client.data.inventory)
        result: List[Unique2UnitPlan] = []
        for unit_id in unit_ids:
            unit = self.client.data.unit[unit_id]
            if len(unit.unique_equip_slot or []) < 2:
                continue
            slot1 = unit.unique_equip_slot[0]
            slot2 = unit.unique_equip_slot[1]
            current_level = slot2.enhancement_level or 0
            if current_level >= max_level:
                continue

            target_pt = db.get_unique_equip_pt_from_level(2, max_level)
            current_pt = slot2.enhancement_pt or 0
            needed = max(0, target_pt - current_pt)
            if not slot1.is_slot and unit_id not in planned_unique1:
                result.append(
                    Unique2UnitPlan(
                        unit_id=unit_id,
                        current_level=current_level,
                        target_level=max_level,
                        pure_memory_needed=needed,
                        pure_memory_use=Counter(),
                        wait_reason="需先装备专武1，为避免绕过心碎规划本次暂缓",
                    )
                )
                continue

            consume: Counter = Counter()
            left = needed
            kana = db.unit_data[unit_id].kana
            for kana_id in db.unit_kana_ids[kana]:
                token = db.unit_to_pure_memory.get(kana_id)
                if not token or token in consume:
                    continue
                count = min(left, max(0, inventory[token] or 0))
                if count:
                    consume[token] += count
                    left -= count
                if left <= 0:
                    break

            if left > 0:
                result.append(
                    Unique2UnitPlan(
                        unit_id=unit_id,
                        current_level=current_level,
                        target_level=max_level,
                        pure_memory_needed=needed,
                        pure_memory_use=Counter(),
                        wait_reason=f"同名纯净记忆不足{left}片",
                    )
                )
                continue

            inventory.subtract(consume)
            result.append(
                Unique2UnitPlan(
                    unit_id=unit_id,
                    current_level=current_level,
                    target_level=max_level,
                    pure_memory_needed=needed,
                    pure_memory_use=consume,
                )
            )
        return result

    async def _build_plan(self) -> SmartEnhancePlan:
        unit_ids = sorted(self.client.data.unit)
        shop_response = await self.client.get_shop_item_list()
        shop_items = self._goddess_shop_items(shop_response.shop_list or [])
        growth_limits = await self._growth_limits(unit_ids)

        star_inputs, ring_inventory, general_ring_id = self._star_inputs(
            unit_ids, shop_items
        )
        star_plan = plan_star_and_exceed(
            star_inputs,
            ring_inventory,
            general_ring_id,
            self.get_config("smart_unit_enhance_ring_keep"),
        )
        unique1_glow_balls = self._unique1_glow_ball_plan(
            star_plan, growth_limits
        )
        for assignment in unique1_glow_balls.assignments:
            growth_limits[assignment.unit_id] = db.growth_parameter_unique[
                assignment.growth_id
            ]

        heart_inventory = self.client.data.get_inventory(db.xinsui)
        heart_keep = self.get_config("smart_unit_enhance_heart_keep")
        unique1 = self._plan_unique1_with_finisher_purchases(
            star_plan,
            growth_limits,
            heart_inventory,
            heart_keep,
        )
        purchases = self._purchase_plans(star_plan, shop_items)
        planned_unique1 = {item.unit_id for item in unique1.units if item.source.eligible and item.target_level > 0}
        unique2 = self._unique2_plans(unit_ids, planned_unique1)

        relevant_specific_rings = {
            source.specific_ring_id for source in star_inputs
            if source.specific_ring_id
            and source.specific_ring_id != general_ring_id
        }
        return SmartEnhancePlan(
            star_exceed=star_plan,
            goddess_purchases=purchases,
            unique1_glow_balls=unique1_glow_balls,
            unique2=unique2,
            unique1=unique1,
            amulet_inventory=self.client.data.get_shop_gold(
                eSystemId.MEMORY_PIECE_SHOP
            ),
            specific_ring_inventory=sum(
                ring_inventory[ring_id] for ring_id in relevant_specific_rings
            ),
            large_heart_inventory=self.client.data.get_inventory(db.heart),
        )

    @staticmethod
    def _brief_unit_names(unit_ids: Sequence[int], limit: int = 6) -> str:
        unit_ids = sorted(set(unit_ids))
        names = [db.get_unit_name(unit_id) for unit_id in unit_ids[:limit]]
        suffix = f"等{len(unit_ids)}人" if len(unit_ids) > limit else ""
        return "、".join(names) + suffix

    def _log_plan(self, plan: SmartEnhancePlan, execute: bool) -> None:
        resources = plan.resources
        star = plan.star_exceed
        star_by_unit = {item.unit_id: item for item in star.units}
        unique1 = plan.unique1
        mode = "执行" if execute else "预览"
        self._log(f"智能强化：{mode}")
        self._log(
            f"资源：母猪石 库存{plan.amulet_inventory}/消耗{resources.amulets}/"
            f"缺口{plan.amulet_deficit}；通用戒指 库存{star.general_ring_inventory}/"
            f"消耗{resources.general_rings}/保留{star.general_ring_keep}；"
            f"专属戒指 库存{plan.specific_ring_inventory}/消耗{resources.specific_rings}"
        )
        heart_extra = f"；大心{plan.large_heart_inventory}未计" if plan.large_heart_inventory else ""
        self._log(
            f"心碎：库存{unique1.heart_inventory}/消耗{resources.hearts}/"
            f"保留{unique1.heart_keep}{heart_extra}"
        )
        glow_balls = plan.unique1_glow_balls
        saved = sum(db.get_unique_equip_material_demand(
            a.unit_id, 1, 0, db.growth_parameter_unique[a.growth_id].unique_equip_rank_1
        )[db.xinsui] for a in glow_balls.assignments)
        self._log(f'突破戒指仅替代记忆碎片；专武球免费上限内预计节省{saved}心碎（含大心折算）')
        self._log(
            f"专武球：库存{glow_balls.inventory}/消耗{resources.unique1_glow_balls}/"
            f"保留{glow_balls.keep}（最低等级优先）"
        )
        if glow_balls.assignments:
            level_counts = Counter(
                assignment.target_level for assignment in glow_balls.assignments
            )
            levels = "、".join(
                f"{level}级x{count}" for level, count in sorted(level_counts.items())
            )
            self._log(
                f"专武球分配：{levels}；"
                f"{self._brief_unit_names([item.unit_id for item in glow_balls.assignments])}"
            )
        bank = self.client.data.user_gold_bank_info
        bank_mana = bank.bank_gold if bank else 0
        mana = self.client.data.get_mana()
        mana_limit = self.client.data.settings.limit.limit_gold
        fill_to = min(mana_limit, mana + bank_mana)
        self._log(
            f"玛娜：持有{mana / self.E:.2f}亿，钱包{bank_mana / self.E:.2f}亿，"
            f"执行可提至{fill_to / self.E:.2f}亿"
        )

        star_up = [item for item in star.units if item.target_rarity > item.source.current_rarity]
        general_exceed = [item for item in star.units if item.exceed_method == EXCEED_GENERAL_RING]
        specific_exceed = [item for item in star.units if item.exceed_method == EXCEED_SPECIFIC_RING]
        memory_exceed = [item for item in star.units if item.exceed_method == EXCEED_MEMORY]
        wait_star = [
            item.unit_id for item in star.units
            if item.source.current_rarity < 5 and item.target_rarity < 5
        ]
        wait_exceed = [
            item.unit_id for item in star.units
            if item.target_rarity >= 5 and not item.will_exceed
        ]
        self._log(
            f"星级/突破：升星{len(star_up)}人（购片{sum(item.star_memory_buy for item in star_up)}）；"
            f"通用戒指{len(general_exceed)}人、专属戒指{len(specific_exceed)}人、"
            f"碎片突破{len(memory_exceed)}人；暂缓升星{len(wait_star)}/突破{len(wait_exceed)}"
        )

        unique2_run = [item for item in plan.unique2 if not item.wait_reason]
        unique2_wait = [item.unit_id for item in plan.unique2 if item.wait_reason]
        self._log(
            f"专武2：强化{len(unique2_run)}人，纯净记忆"
            f"{sum(item.pure_memory_needed for item in unique2_run)}；暂缓{len(unique2_wait)}"
        )

        glow_ball_unit_ids = {
            item.unit_id for item in glow_balls.assignments
        }
        unique1_run = [
            item for item in unique1.units
            if item.source.eligible
            and (
                item.target_level > item.source.current_level
                or item.unit_id in glow_ball_unit_ids
            )
        ]
        phase_units = {
            phase: sum(
                any(allocation.phase == phase for allocation in item.allocations)
                for item in unique1_run
            )
            for phase in ("10/20心碎收尾", "平铺130级", "高专优先")
        }
        unique1_not_ready = [
            item.unit_id for item in unique1.units
            if not item.source.eligible and item.source.stages
        ]
        farm_wait: List[int] = []
        fragment_wait: List[int] = []
        heart_wait: List[int] = []
        for item in unique1.units:
            stage = item.next_stage
            if not item.source.eligible or stage is None:
                continue
            if stage.memory_cost > item.memory_remaining:
                star_item = star_by_unit[item.unit_id]
                purchasable_finisher = (
                    not star_item.source.farmable
                    and star_item.source.can_purchase_memory
                    and item.full_heart_demand in (10, 20)
                )
                if purchasable_finisher:
                    heart_wait.append(item.unit_id)
                elif star_item.source.farmable:
                    farm_wait.append(item.unit_id)
                else:
                    fragment_wait.append(item.unit_id)
            else:
                heart_wait.append(item.unit_id)

        unique1_buy = sum(item.unique1_memory_buy for item in star.units)
        self._log(
            f"专武1：强化{len(unique1_run)}人（收尾{phase_units['10/20心碎收尾']}/"
            f"平铺{phase_units['平铺130级']}/高专{phase_units['高专优先']}），"
            f"专武球{resources.unique1_glow_balls}，角色碎片"
            f"{sum(item.memory_use for item in unique1_run)}（母猪石补{unique1_buy}）；"
            f"暂缓 未五星突破{len(unique1_not_ready)}/待刷{len(farm_wait)}/"
            f"碎片不足{len(fragment_wait)}/心碎预算{len(heart_wait)}"
        )

        blocked = wait_star + wait_exceed + unique2_wait + unique1_not_ready + farm_wait + fragment_wait + heart_wait
        if blocked:
            self._log(f"暂缓角色：{self._brief_unit_names(blocked)}")

    async def _execute_purchase(self, purchase: GoddessPurchasePlan) -> None:
        for segment in purchase.segments:
            await self.client.shop_buy(
                eSystemId.MEMORY_PIECE_SHOP,
                purchase.slot_id,
                segment.quantity,
                segment.total_price,
            )

    async def _execute_star_exceed(self, plan: SmartEnhancePlan) -> Set[int]:
        return await self._apply_stars(plan.star_exceed, plan.goddess_purchases)

    async def _apply_stars(self, stars: StarExceedPlanningResult, orders: Sequence[GoddessPurchasePlan]) -> Set[int]:
        blocked: Set[int] = set()
        purchases = {item.unit_id: item for item in orders}
        for item in stars.units:
            has_action = (
                item.target_rarity > item.source.current_rarity
                or item.unit_id in purchases
                or item.exceed_method in (
                    EXCEED_SPECIFIC_RING,
                    EXCEED_GENERAL_RING,
                    EXCEED_MEMORY,
                )
            )
            if not has_action:
                continue

            self.unit_id = item.unit_id
            try:
                mana = sum(db.unit_rarity[item.unit_id][r].consume_gold
                           for r in range(self.unit.unit_rarity + 1, item.target_rarity + 1))
                if item.exceed_ring_id and not self.unit.exceed_stage:
                    keep = stars.general_ring_keep if item.exceed_method == EXCEED_GENERAL_RING else 0
                    if self.client.data.get_inventory((eInventoryType.Item, item.exceed_ring_id)) <= keep:
                        raise AbortError('突破戒指不足或已达到保留量')
                if item.unit_id in purchases:
                    purchase = purchases[item.unit_id]
                    token = (eInventoryType.Item, purchase.memory_id)
                    before = self.client.data.get_inventory(token)
                    if before != item.source.memory_inventory or self.unit.unit_rarity != item.source.current_rarity:
                        raise AbortError('碎片库存或星级已变化，取消购买')
                    required_mana = mana
                    if item.will_exceed and not self.unit.exceed_stage:
                        required_mana += db.exceed_level_unit_required[item.unit_id].consume_num_2
                    if self.client.data.get_mana(include_bank=True) < required_mana:
                        raise AbortError('升星与突破玛娜不足，取消购买')
                    await self._execute_purchase(purchase)
                    if self.client.data.get_inventory(token) < before + purchase.quantity:
                        raise AbortError('购买后碎片不足，跳过后续强化')

                if self.unit.unit_rarity < item.target_rarity:
                    if not await self.client.prepare_mana(mana):
                        raise AbortError(f"升星需要Mana {mana}，当前不足")
                    memory_token = (
                        eInventoryType.Item,
                        db.unit_to_memory[item.unit_id],
                    )
                    await self.client.unit_multi_evolution(
                        unit_id=item.unit_id,
                        current_rarity=self.unit.unit_rarity,
                        after_rarity=item.target_rarity,
                        current_gold_num=self.client.data.get_mana(),
                        current_memory_piece_num=self.client.data.get_inventory(
                            memory_token
                        ),
                    )

                if self.unit.unit_rarity < item.target_rarity:
                    raise AbortError('升星后未达到计划星级')
                if self.unit.exceed_stage:
                    continue
                if not item.will_exceed or self.unit.unit_rarity < 5:
                    continue

                exceed = db.exceed_level_unit_required[item.unit_id]
                if not await self.client.prepare_mana(exceed.consume_num_2):
                    raise AbortError(
                        f"突破需要Mana {exceed.consume_num_2}，当前不足"
                    )
                if item.exceed_method in (
                    EXCEED_SPECIFIC_RING,
                    EXCEED_GENERAL_RING,
                ):
                    await self.client.unit_exceed_level_limit_with_exceed_item(
                        item.unit_id, 1, item.exceed_ring_id
                    )
                elif item.exceed_method == EXCEED_MEMORY:
                    memory_token = (
                        eInventoryType.Item,
                        db.unit_to_memory[item.unit_id],
                    )
                    await self.client.unit_exceed_level_limit(
                        unit_id=item.unit_id,
                        exceed_stage=1,
                        cost_item_list=[
                            InventoryInfoPost(
                                type=db.zmana[0],
                                id=db.zmana[1],
                                count=exceed.consume_num_2,
                            ),
                            InventoryInfoPost(
                                type=memory_token[0],
                                id=memory_token[1],
                                count=exceed.consume_num_1,
                            ),
                        ],
                    )
            except Exception as error:
                blocked.add(item.unit_id)
                self._warn(f"{self.unit_name}星级/突破执行失败：{error}")
        return blocked

    async def _execute_unique1_glow_balls(
        self, result: Unique1GlowBallPlanningResult, blocked_units: Optional[Set[int]] = None
    ) -> Set[int]:
        blocked = set(blocked_units or ())
        for assignment in result.assignments:
            if assignment.unit_id in blocked:
                continue
            self.unit_id = assignment.unit_id
            try:
                if self.unit.unit_rarity < 5 or not self.unit.exceed_stage:
                    raise AbortError("未完成五星突破")
                slot = self.unit.unique_equip_slot[0] if self.unit.unique_equip_slot else None
                if slot and slot.is_slot:
                    raise AbortError("专武1已装备，取消本次专武球分配")
                unique1_id = db.unit_unique_equip[1][assignment.unit_id].equip_id
                if self.client.data.get_inventory(
                    (eInventoryType.Equip, unique1_id)
                ) > 0:
                    raise AbortError("已有制作完成的专武1，取消本次专武球分配")

                planned_limit = db.growth_parameter_unique[assignment.growth_id]
                actual_limit = await self.is_unique_growth_unit()
                if actual_limit is None:
                    self._log(
                        f"{self.unit_name}使用{db.get_item_name(assignment.item_id)}"
                    )
                    await self.client.set_growth_item_unique(
                        assignment.unit_id, assignment.item_id
                    )
                    actual_limit = await self.is_unique_growth_unit()

                if (
                    actual_limit is None
                    or actual_limit.unique_equip_rank_1
                    < planned_limit.unique_equip_rank_1
                    or actual_limit.unique_equip_strength_point_1
                    < planned_limit.unique_equip_strength_point_1
                ):
                    raise AbortError("专武球生效等级低于规划等级")
            except Exception as error:
                blocked.add(assignment.unit_id)
                self._warn(f"{self.unit_name}专武球使用失败：{error}")
        return blocked

    async def _execute_unique2(
        self,
        plans: Sequence[Unique2UnitPlan],
        blocked_glow_ball_units: Optional[Set[int]] = None,
    ) -> None:
        blocked_glow_ball_units = blocked_glow_ball_units or set()
        for item in plans:
            if item.wait_reason or item.unit_id in blocked_glow_ball_units:
                continue
            self.unit_id = item.unit_id
            try:
                if not self.unit.unique_equip_slot[0].is_slot:
                    raise AbortError('专武1尚未装备，跳过专武2')
                slot = self.unit.unique_equip_slot[1]
                if (slot.enhancement_level or 0) < item.target_level:
                    log_start = len(self.log)
                    try:
                        await self.unit_unique_equip2_enhance_aware(item.target_level)
                    finally:
                        del self.log[log_start:]
            except Exception as error:
                self._warn(f"{self.unit_name}专武2强化失败：{error}")

    async def _execute_unique1(
        self,
        result: Unique1PlanningResult,
        blocked_glow_ball_units: Optional[Set[int]] = None,
    ) -> None:
        blocked_glow_ball_units = blocked_glow_ball_units or set()
        by_unit = {item.unit_id: item for item in result.units}
        execution_order = list(result.allocation_order)
        execution_order.extend(
            item.unit_id for item in result.units
            if item.unit_id not in execution_order
            and item.source.eligible
            and item.target_level > 0
        )

        for unit_id in execution_order:
            if unit_id in blocked_glow_ball_units:
                continue
            item = by_unit[unit_id]
            self.unit_id = unit_id
            try:
                if self.unit.unit_rarity < 5 or not self.unit.exceed_stage:
                    self._warn(f"{self.unit_name}未完成五星突破，跳过专武1")
                    continue
                slot = self.unit.unique_equip_slot[0]
                current_level = slot.enhancement_level or 0
                if current_level >= item.target_level:
                    continue
                if item.heart_use and self.client.data.get_inventory(db.xinsui) < result.heart_keep + item.heart_use:
                    raise AbortError('本次消耗将低于心碎保留量')
                limit = await self.is_unique_growth_unit()
                log_start = len(self.log)
                try:
                    await self.unit_unique_equip1_enhance_aware(
                        item.target_level, limit
                    )
                finally:
                    del self.log[log_start:]
            except Exception as error:
                self._warn(f"{self.unit_name}专武1强化失败：{error}")


@description(
    "自动规划全部已持有角色的五星、等级突破、专武2和专武1。"
    "\n地图可刷角色不使用母猪石；不可刷角色可购买碎片升五星，40片突破可继续购买，120片突破只使用戒指。"
    "\n未开专武1且升星、突破后角色碎片不足50时，可使用保留数量之外的专武球，并从最低等级的专武球开始分配。"
    "\n专武1保留设置数量的心碎，依次优先完成仅差10/20心碎的角色、平铺到130级、再优先提升已有高等级专武；10/20心碎收尾角色缺少不可刷碎片时会使用母猪石补齐。"
    "\n默认仅预览，玛娜按需提取。"
)
@name("智能强化所有角色")
@booltype("smart_unit_enhance_execute", "执行强化", False)
@inttype("smart_unit_enhance_ring_keep", "通用戒指保留", 10, list(range(101)))
@inttype("smart_unit_enhance_ball_keep", "专武球保留", 3, [0, 1, 3, 5])
@inttype("smart_unit_enhance_heart_keep", "心碎保留", 500, list(range(5001)))
@default(False)
class smart_unit_enhance(EnhanceController):
    async def do_task(self, client: pcrclient):
        self.client = client
        execute = self.get_config("smart_unit_enhance_execute")
        plan = await self._build_plan()
        self._log_plan(plan, execute)

        if not execute:
            return
        if plan.amulet_deficit:
            raise AbortError(
                f"母猪石不足，计划消耗{plan.resources.amulets}，"
                f"库存{plan.amulet_inventory}，缺口{plan.amulet_deficit}；未执行任何强化"
            )

        before = self.client.data.get_inventory(db.xinsui) + 10 * self.client.data.get_inventory(db.heart)
        blocked = await self._execute_star_exceed(plan)
        blocked = await self._execute_unique1_glow_balls(plan.unique1_glow_balls, blocked)
        await self._execute_unique1(plan.unique1, blocked)
        await self._execute_unique2(plan.unique2, blocked)
        after = self.client.data.get_inventory(db.xinsui) + 10 * self.client.data.get_inventory(db.heart)
        self._log(f'心碎折合余额：{before} → {after}，实际净消耗{before - after}')
        self._log("执行结束，失败项见警告" if self.is_warn else "执行完成")


@name('新角色一键养成')
@description('仅处理指定角色。用母猪石补五星和40片突破（含可刷角色）；优先专属戒指，通用留底后先120再40。免费同步装备，补齐等级和技能，不碰专武和原矿。')
@unitlist('new_unit_ids', '指定新角色（必选）')
@inttype('new_unit_ring_keep', '通用戒指保留', 0, list(range(101)))
@booltype('new_unit_execute', '执行养成', False)
@default(False)
class new_unit_growth(EnhanceController, SyncGrowthController):
    async def do_task(self, client: pcrclient):
        self.client = client
        self.use_raw_ore = False
        ids = sorted({int(uid) for uid in self.get_config('new_unit_ids')})
        if not ids or any(uid not in client.data.unit or uid not in db.unit_to_memory for uid in ids):
            raise AbortError('请明确选择已持有且支持养成的角色，不会自动选择全员')
        target = self._current_sync_state()
        if not target.rank:
            raise AbortError('同步器尚未开放，未执行养成')
        shop = self._goddess_shop_items((await client.get_shop_item_list()).shop_list or [])
        inputs, rings, ring_id = self._star_inputs(ids, shop)
        stars = plan_star_and_exceed(inputs, rings, ring_id, self.get_config('new_unit_ring_keep'),
                                     buy_farmable=True)
        orders = self._purchase_plans(stars, shop)
        cost = sum(order.total_price for order in orders)
        self._log(f'仅选中{len(ids)}人，免费同步到{self._format_state(target)}，预计母猪石{cost}')
        for item in stars.units:
            self._log(f'{db.get_unit_name(item.unit_id)}：{item.target_rarity}星，补买{item.memory_purchase}片，'
                      f'戒指{int(bool(item.exceed_ring_id))}，碎片突破{item.exceed_memory_use + item.exceed_memory_buy}片')
            if item.notes:
                self._warn('；'.join(item.notes))
        if not self.get_config('new_unit_execute'):
            return
        if cost > client.data.get_shop_gold(eSystemId.MEMORY_PIECE_SHOP):
            raise AbortError('母猪石不足，未执行养成')
        blocked = await self._apply_stars(stars, orders)
        for uid in ids:
            if uid in blocked:
                continue
            self.unit_id = uid
            try:
                # Raise the level first; skills may still be locked at the initial rank.
                free_level = min(self._unit_level_skill_targets(uid)[0],
                                 client.data.get_synchro_parameter().unit_level or 0)
                if self.unit.unit_level < free_level:
                    await client.unit_free_level_up(uid, free_level)
                await self._reach_state(target, free_only=True)
                await self._sync_level_and_skills(uid)
                if not self._is_unit_synced_to_limits(uid, target) or (self.unit.unit_rarity < 5 or not self.unit.exceed_stage):
                    raise AbortError('同步后仍未达到目标练度')
                self._log(f'{self.unit_name}：{self.unit.unit_rarity}星，突破{self.unit.exceed_stage}，等级{self.unit.unit_level}')
            except Exception as error:
                self._warn(f'{self.unit_name}同步失败：{error}')
