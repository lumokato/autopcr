def matches_ex_equip(database, unit_id: int, category: int, equipment) -> bool:
    """Check a candidate before scoring it or moving its serial from another slot."""
    if not equipment or not category or equipment.category != category:
        return False
    if equipment.talent_id and database.unit_talent.get(unit_id) != equipment.talent_id:
        return False
    restriction = equipment.restriction_id
    return not restriction or unit_id in database.ex_equipment_restriction_units.get(restriction, ())
