from src.tools.tools import (
    TOOL_REGISTRY,
    calculate_order_total,
    calc_shipping,
    check_stock,
    compare_products,
    estimate_tax,
    get_discount,
    get_policy,
    get_product_details,
    list_payment_methods,
    search_products,
    track_order,
)


def test_check_stock_returns_price_stock_status_and_weight_for_valid_item():
    result = check_stock("iPhone")

    assert result["ok"] is True
    assert result["data"] == {
        "item_name": "iPhone",
        "price": 25_000_000,
        "stock": 15,
        "status": "in_stock",
        "weight_kg": 0.4,
    }


def test_check_stock_returns_structured_error_for_unknown_item():
    result = check_stock("Pixel")

    assert result["ok"] is False
    assert result["error"] == "item_not_found"
    assert "Pixel" in result["message"]


def test_check_stock_returns_structured_error_for_missing_item_name():
    result = check_stock("")

    assert result["ok"] is False
    assert result["error"] == "invalid_item_name"


def test_get_discount_returns_coupon_validity_for_known_coupon():
    result = get_discount("winner")

    assert result["ok"] is True
    assert result["data"] == {
        "coupon_code": "WINNER",
        "discount_percent": 10,
        "valid": True,
    }


def test_get_discount_returns_invalid_coupon_as_business_data():
    result = get_discount("LEGACY")

    assert result["ok"] is True
    assert result["data"] == {
        "coupon_code": "LEGACY",
        "discount_percent": 0,
        "valid": False,
    }


def test_get_discount_returns_structured_error_for_missing_coupon_code():
    result = get_discount(None)

    assert result["ok"] is False
    assert result["error"] == "invalid_coupon_code"


def test_calc_shipping_returns_cost_and_eta_for_supported_destination():
    result = calc_shipping(weight=0.8, destination="Hanoi")

    assert result["ok"] is True
    assert result["data"] == {
        "destination": "Hanoi",
        "shipping_cost": 38_000,
        "estimated_days": 1,
    }


def test_calc_shipping_returns_structured_error_for_invalid_weight():
    result = calc_shipping(weight=0, destination="Hanoi")

    assert result["ok"] is False
    assert result["error"] == "invalid_weight"


def test_calc_shipping_returns_structured_error_for_unsupported_destination():
    result = calc_shipping(weight=0.5, destination="Atlantis")

    assert result["ok"] is False
    assert result["error"] == "destination_not_supported"
    assert "Atlantis" in result["message"]


def test_tools_are_deterministic_for_same_input():
    assert check_stock("iPad") == check_stock("iPad")
    assert get_discount("WINNER") == get_discount("WINNER")
    assert calc_shipping(0.5, "Saigon") == calc_shipping(0.5, "Saigon")
    assert estimate_tax(100_000, "VN") == estimate_tax(100_000, "VN")
    assert search_products("ios", True) == search_products("ios", True)


def test_tool_registry_contains_expected_tools():
    assert set(TOOL_REGISTRY) == {
        "check_stock",
        "search_products",
        "get_product_details",
        "compare_products",
        "get_discount",
        "get_policy",
        "calc_shipping",
        "list_payment_methods",
        "track_order",
        "estimate_tax",
        "calculate_order_total",
        "calculate_inventory_total",
    }


def test_search_products_returns_matching_in_stock_products():
    result = search_products("ios", in_stock_only=True)

    assert result["ok"] is True
    assert result["data"]["count"] == 2
    assert {item["item_name"] for item in result["data"]["matches"]} == {"iPhone", "iPad"}


def test_search_products_can_list_all_products_with_wildcard():
    result = search_products("*")

    assert result["ok"] is True
    assert result["data"]["count"] == 3
    assert {item["item_name"] for item in result["data"]["matches"]} == {"iPhone", "iPad", "MacBook"}


def test_search_products_can_list_only_products_in_stock_with_empty_query():
    result = search_products("", in_stock_only=True)

    assert result["ok"] is True
    assert result["data"]["count"] == 2
    assert {item["item_name"] for item in result["data"]["matches"]} == {"iPhone", "iPad"}


def test_get_product_details_returns_warranty_and_tags():
    result = get_product_details("MacBook")

    assert result["ok"] is True
    assert result["data"]["warranty_months"] == 24
    assert "work" in result["data"]["tags"]


def test_compare_products_returns_cheapest_and_most_available():
    result = compare_products(["iPhone", "iPad"])

    assert result["ok"] is True
    assert result["data"]["cheapest"] == "iPad"
    assert result["data"]["most_available"] == "iPhone"


def test_get_policy_returns_known_policy():
    result = get_policy("return")

    assert result["ok"] is True
    assert result["data"]["title"] == "Return policy"


def test_list_payment_methods_returns_available_methods():
    result = list_payment_methods()

    assert result["ok"] is True
    assert len(result["data"]["methods"]) == 3


def test_track_order_returns_order_status():
    result = track_order("a1001")

    assert result["ok"] is True
    assert result["data"]["order_id"] == "A1001"
    assert result["data"]["status"] == "packed"


def test_estimate_tax_returns_tax_amount_for_supported_country():
    result = estimate_tax(100_000, "VN")

    assert result["ok"] is True
    assert result["data"] == {
        "country_code": "VN",
        "tax_rate": 0.08,
        "tax_amount": 8_000,
        "total_after_tax": 108_000,
    }


def test_estimate_tax_returns_structured_error_for_unsupported_country():
    result = estimate_tax(100_000, "XX")

    assert result["ok"] is False
    assert result["error"] == "country_not_supported"


def test_estimate_tax_returns_structured_error_for_invalid_amount():
    result = estimate_tax(-1, "VN")

    assert result["ok"] is False
    assert result["error"] == "invalid_amount"


def test_calculate_order_total_returns_exact_total():
    result = calculate_order_total(
        unit_price=25_000_000,
        quantity=2,
        discount_percent=10,
        shipping_cost=38_000,
    )

    assert result["ok"] is True
    assert result["data"] == {
        "unit_price": 25_000_000,
        "quantity": 2,
        "subtotal": 50_000_000,
        "discount_percent": 10,
        "discount_amount": 5_000_000,
        "shipping_cost": 38_000,
        "total": 45_038_000,
    }


def test_calculate_order_total_returns_structured_error_for_invalid_quantity():
    result = calculate_order_total(
        unit_price=25_000_000,
        quantity=0,
        discount_percent=10,
        shipping_cost=38_000,
    )

    assert result["ok"] is False
    assert result["error"] == "invalid_quantity"
