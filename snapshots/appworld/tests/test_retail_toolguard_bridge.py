from __future__ import annotations

import unittest
from pathlib import Path

from tau2.domains.retail.data_model import RetailDB
from tau2.utils.utils import DATA_DIR

from acg.baselines.toolguard_retail import RetailToolGuardShadowTools


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "retail_official" / "data" / "tau2" / "domains" / "retail" / "db.json"
if not DB_PATH.is_file():
    DB_PATH = DATA_DIR / "tau2" / "domains" / "retail" / "db.json"


class RetailToolGuardBridgeTests(unittest.TestCase):
    def test_variant_product_id_is_derived_from_frozen_shadow_db(self):
        db = RetailDB.load(DB_PATH)
        product_id, product = next(iter(db.products.items()))
        item_id = next(iter(product.variants))
        original = db.products[product_id].variants[item_id]
        bridged = RetailToolGuardShadowTools(db).get_item_details(item_id)
        self.assertFalse(hasattr(original, "product_id"))
        self.assertEqual(bridged.product_id, product_id)
        self.assertEqual(bridged.item_id, item_id)


if __name__ == "__main__":
    unittest.main()
