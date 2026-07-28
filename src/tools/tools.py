from typing import Any, Dict


CATALOG = {
    "iphone": {
        "display_name": "iPhone",
        "price": 25_000_000,
        "stock": 15,
        "weight_kg": 0.4,
        "category": "phone",
        "warranty_months": 12,
        "tags": ["mobile", "camera", "ios"],
    },
    "ipad": {
        "display_name": "iPad",
        "price": 18_000_000,
        "stock": 8,
        "weight_kg": 0.5,
        "category": "tablet",
        "warranty_months": 12,
        "tags": ["tablet", "drawing", "ios"],
    },
    "macbook": {
        "display_name": "MacBook",
        "price": 35_000_000,
        "stock": 0,
        "weight_kg": 2.0,
        "category": "laptop",
        "warranty_months": 24,
        "tags": ["laptop", "work", "macos"],
    },
}

COUPONS = {
    "WINNER": {"discount_percent": 10, "valid": True},
    "LEGACY": {"discount_percent": 0, "valid": False},
}

SHIPPING_TABLE = {
    "hanoi": {"base_cost": 30_000, "per_kg": 10_000, "estimated_days": 1},
    "saigon": {"base_cost": 35_000, "per_kg": 12_000, "estimated_days": 2},
}

TAX_RATES = {
    "VN": 0.08,
    "SG": 0.09,
    "US": 0.0,
}

POLICIES = {
    "return": {
        "title": "Return policy",
        "answer": "Eligible unused items can be returned within 30 days with receipt.",
    },
    "warranty": {
        "title": "Warranty policy",
        "answer": "Warranty covers manufacturer defects. Duration depends on the product.",
    },
    "shipping": {
        "title": "Shipping policy",
        "answer": "Supported destinations in this demo are Hanoi and Saigon.",
    },
    "hours": {
        "title": "Working hours",
        "answer": "Support is available from 9:00 to 18:00, Monday to Friday.",
    },
}

ORDERS = {
    "A1001": {"status": "packed", "eta_days": 1, "destination": "Hanoi"},
    "B2002": {"status": "in_transit", "eta_days": 2, "destination": "Saigon"},
    "C3003": {"status": "delivered", "eta_days": 0, "destination": "Hanoi"},
}

PAYMENT_METHODS = [
    {"name": "Credit card", "fee_percent": 0, "available": True},
    {"name": "Bank transfer", "fee_percent": 0, "available": True},
    {"name": "Cash on delivery", "fee_percent": 1, "available": True},
]


def _error(error: str, message: str) -> Dict[str, Any]:
    return {"ok": False, "error": error, "message": message}


def check_stock(item_name: str) -> Dict[str, Any]:
    """
    Check catalog price and stock for a product.

    Args:
        item_name: Product name, such as "iPhone", "iPad", or "MacBook".

    Returns:
        On success: {"ok": True, "data": {"item_name", "price", "stock", "status", "weight_kg"}}
        On business error: {"ok": False, "error": "...", "message": "..."}
    """
    if not isinstance(item_name, str) or not item_name.strip():
        return _error("invalid_item_name", "item_name must be a non-empty string.")

    item = CATALOG.get(item_name.strip().lower())
    if item is None:
        return _error("item_not_found", f"Item '{item_name}' was not found in the catalog.")

    status = "in_stock" if item["stock"] > 0 else "out_of_stock"
    return {
        "ok": True,
        "data": {
            "item_name": item["display_name"],
            "price": item["price"],
            "stock": item["stock"],
            "status": status,
            "weight_kg": item["weight_kg"],
        },
    }


def search_products(query: str, in_stock_only: bool = False) -> Dict[str, Any]:
    """
    Search the product catalog by name, category, or tag.

    Args:
        query: Search text such as "phone", "ios", "work", or "*" to list all products.
        in_stock_only: Whether to filter out products with zero stock.
    """
    if not isinstance(query, str):
        return _error("invalid_query", "query must be a string.")
    if not isinstance(in_stock_only, bool):
        return _error("invalid_in_stock_only", "in_stock_only must be a boolean.")

    normalized_query = query.strip().lower()
    list_all = normalized_query in {
        "",
        "*",
        "all",
        "all products",
        "inventory",
        "stock",
        "catalog",
        "tat ca",
        "tất cả",
        "kho",
    }
    matches = []
    for key, item in CATALOG.items():
        haystack = " ".join(
            [
                key,
                item["display_name"].lower(),
                item["category"].lower(),
                " ".join(item["tags"]).lower(),
            ]
        )
        if (list_all or normalized_query in haystack) and (not in_stock_only or item["stock"] > 0):
            matches.append(
                {
                    "item_name": item["display_name"],
                    "price": item["price"],
                    "stock": item["stock"],
                    "category": item["category"],
                }
            )

    return {"ok": True, "data": {"query": query.strip(), "matches": matches, "count": len(matches)}}


def get_product_details(item_name: str) -> Dict[str, Any]:
    """
    Return richer product details beyond stock and price.

    Args:
        item_name: Product name, such as "iPhone", "iPad", or "MacBook".
    """
    if not isinstance(item_name, str) or not item_name.strip():
        return _error("invalid_item_name", "item_name must be a non-empty string.")

    item = CATALOG.get(item_name.strip().lower())
    if item is None:
        return _error("item_not_found", f"Item '{item_name}' was not found in the catalog.")

    return {
        "ok": True,
        "data": {
            "item_name": item["display_name"],
            "price": item["price"],
            "stock": item["stock"],
            "category": item["category"],
            "weight_kg": item["weight_kg"],
            "warranty_months": item["warranty_months"],
            "tags": item["tags"],
        },
    }


def compare_products(item_names: list[str]) -> Dict[str, Any]:
    """
    Compare multiple known products.

    Args:
        item_names: List of product names to compare.
    """
    if not isinstance(item_names, list) or len(item_names) < 2:
        return _error("invalid_item_names", "item_names must contain at least two product names.")

    products = []
    missing = []
    for item_name in item_names:
        if not isinstance(item_name, str) or not item_name.strip():
            return _error("invalid_item_name", "each item name must be a non-empty string.")
        item = CATALOG.get(item_name.strip().lower())
        if item is None:
            missing.append(item_name)
            continue
        products.append(
            {
                "item_name": item["display_name"],
                "price": item["price"],
                "stock": item["stock"],
                "category": item["category"],
                "warranty_months": item["warranty_months"],
                "weight_kg": item["weight_kg"],
            }
        )

    if missing:
        return _error("item_not_found", f"Unknown products: {', '.join(missing)}.")

    cheapest = min(products, key=lambda product: product["price"])
    most_available = max(products, key=lambda product: product["stock"])
    return {
        "ok": True,
        "data": {
            "products": products,
            "cheapest": cheapest["item_name"],
            "most_available": most_available["item_name"],
        },
    }


def get_discount(coupon_code: str) -> Dict[str, Any]:
    """
    Validate a coupon code and return its discount.

    Args:
        coupon_code: Coupon code, such as "WINNER" or "LEGACY".

    Returns:
        On success: {"ok": True, "data": {"coupon_code", "discount_percent", "valid"}}
        On business error: {"ok": False, "error": "...", "message": "..."}
    """
    if not isinstance(coupon_code, str) or not coupon_code.strip():
        return _error("invalid_coupon_code", "coupon_code must be a non-empty string.")

    normalized_code = coupon_code.strip().upper()
    coupon = COUPONS.get(normalized_code)
    if coupon is None:
        return _error("coupon_not_found", f"Coupon '{coupon_code}' was not found.")

    return {
        "ok": True,
        "data": {
            "coupon_code": normalized_code,
            "discount_percent": coupon["discount_percent"],
            "valid": coupon["valid"],
        },
    }


def get_policy(policy_type: str) -> Dict[str, Any]:
    """
    Retrieve a deterministic support policy.

    Args:
        policy_type: One of "return", "warranty", "shipping", or "hours".
    """
    if not isinstance(policy_type, str) or not policy_type.strip():
        return _error("invalid_policy_type", "policy_type must be a non-empty string.")

    normalized_type = policy_type.strip().lower()
    policy = POLICIES.get(normalized_type)
    if policy is None:
        return _error(
            "policy_not_found",
            f"Policy '{policy_type}' was not found.",
        )

    return {
        "ok": True,
        "data": {
            "policy_type": normalized_type,
            "title": policy["title"],
            "answer": policy["answer"],
        },
    }


def calc_shipping(weight: float, destination: str) -> Dict[str, Any]:
    """
    Calculate shipping cost for a package.

    Args:
        weight: Package weight in kilograms. Must be greater than 0.
        destination: Shipping destination, currently "Hanoi" or "Saigon".

    Returns:
        On success: {"ok": True, "data": {"shipping_cost", "estimated_days", "destination"}}
        On business error: {"ok": False, "error": "...", "message": "..."}
    """
    if not isinstance(weight, (int, float)) or weight <= 0:
        return _error("invalid_weight", "weight must be a positive number.")

    if not isinstance(destination, str) or not destination.strip():
        return _error("invalid_destination", "destination must be a non-empty string.")

    normalized_destination = destination.strip().lower()
    shipping = SHIPPING_TABLE.get(normalized_destination)
    if shipping is None:
        return _error(
            "destination_not_supported",
            f"Destination '{destination}' is not supported.",
        )

    shipping_cost = int(shipping["base_cost"] + weight * shipping["per_kg"])
    return {
        "ok": True,
        "data": {
            "destination": destination.strip(),
            "shipping_cost": shipping_cost,
            "estimated_days": shipping["estimated_days"],
        },
    }


def list_payment_methods() -> Dict[str, Any]:
    """List supported payment methods and fees."""
    return {"ok": True, "data": {"methods": PAYMENT_METHODS}}


def track_order(order_id: str) -> Dict[str, Any]:
    """
    Return deterministic order status for demo order IDs.

    Args:
        order_id: Example order ID such as "A1001", "B2002", or "C3003".
    """
    if not isinstance(order_id, str) or not order_id.strip():
        return _error("invalid_order_id", "order_id must be a non-empty string.")

    normalized_id = order_id.strip().upper()
    order = ORDERS.get(normalized_id)
    if order is None:
        return _error("order_not_found", f"Order '{order_id}' was not found.")

    return {
        "ok": True,
        "data": {
            "order_id": normalized_id,
            "status": order["status"],
            "eta_days": order["eta_days"],
            "destination": order["destination"],
        },
    }


def estimate_tax(amount: float, country_code: str) -> Dict[str, Any]:
    """
    Estimate VAT/sales tax for a purchase amount.

    Args:
        amount: Purchase amount before tax. Must be greater than or equal to 0.
        country_code: Two-letter country code, such as "VN", "SG", or "US".

    Returns:
        On success: {"ok": True, "data": {"country_code", "tax_rate", "tax_amount", "total_after_tax"}}
        On business error: {"ok": False, "error": "...", "message": "..."}
    """
    if not isinstance(amount, (int, float)) or amount < 0:
        return _error("invalid_amount", "amount must be a non-negative number.")

    if not isinstance(country_code, str) or not country_code.strip():
        return _error("invalid_country_code", "country_code must be a non-empty string.")

    normalized_country = country_code.strip().upper()
    if normalized_country not in TAX_RATES:
        return _error(
            "country_not_supported",
            f"Country code '{country_code}' is not supported.",
        )

    tax_rate = TAX_RATES[normalized_country]
    tax_amount = int(round(amount * tax_rate))
    return {
        "ok": True,
        "data": {
            "country_code": normalized_country,
            "tax_rate": tax_rate,
            "tax_amount": tax_amount,
            "total_after_tax": int(round(amount + tax_amount)),
        },
    }


def calculate_order_total(
    unit_price: float,
    quantity: int,
    discount_percent: float,
    shipping_cost: float,
) -> Dict[str, Any]:
    """
    Calculate the final order total from grounded tool observations.

    Args:
        unit_price: Unit product price from check_stock.
        quantity: Number of units the customer wants to buy. Must be positive.
        discount_percent: Discount percent from get_discount.
        shipping_cost: Shipping cost from calc_shipping.

    Returns:
        On success: {"ok": True, "data": {"subtotal", "discount_amount", "shipping_cost", "total"}}
        On business error: {"ok": False, "error": "...", "message": "..."}
    """
    if not isinstance(unit_price, (int, float)) or unit_price < 0:
        return _error("invalid_unit_price", "unit_price must be a non-negative number.")
    if not isinstance(quantity, int) or quantity <= 0:
        return _error("invalid_quantity", "quantity must be a positive integer.")
    if not isinstance(discount_percent, (int, float)) or not 0 <= discount_percent <= 100:
        return _error("invalid_discount_percent", "discount_percent must be between 0 and 100.")
    if not isinstance(shipping_cost, (int, float)) or shipping_cost < 0:
        return _error("invalid_shipping_cost", "shipping_cost must be a non-negative number.")

    subtotal = int(round(unit_price * quantity))
    discount_amount = int(round(subtotal * (discount_percent / 100)))
    total = int(round(subtotal - discount_amount + shipping_cost))
    return {
        "ok": True,
        "data": {
            "unit_price": int(round(unit_price)),
            "quantity": quantity,
            "subtotal": subtotal,
            "discount_percent": discount_percent,
            "discount_amount": discount_amount,
            "shipping_cost": int(round(shipping_cost)),
            "total": total,
        },
    }


def calculate_inventory_total(in_stock_only: bool = True) -> Dict[str, Any]:
    """
    Calculate the total cost to buy every unit in the catalog or every in-stock unit.

    Args:
        in_stock_only: Whether to include only products with stock greater than zero.
    """
    if not isinstance(in_stock_only, bool):
        return _error("invalid_in_stock_only", "in_stock_only must be a boolean.")

    items = []
    total = 0
    for item in CATALOG.values():
        if in_stock_only and item["stock"] <= 0:
            continue
        line_total = int(round(item["price"] * item["stock"]))
        total += line_total
        items.append(
            {
                "item_name": item["display_name"],
                "unit_price": item["price"],
                "quantity": item["stock"],
                "line_total": line_total,
            }
        )

    return {
        "ok": True,
        "data": {
            "in_stock_only": in_stock_only,
            "items": items,
            "item_count": len(items),
            "total_quantity": sum(item["quantity"] for item in items),
            "total": total,
        },
    }


TOOL_REGISTRY = {
    "check_stock": check_stock,
    "search_products": search_products,
    "get_product_details": get_product_details,
    "compare_products": compare_products,
    "get_discount": get_discount,
    "get_policy": get_policy,
    "calc_shipping": calc_shipping,
    "list_payment_methods": list_payment_methods,
    "track_order": track_order,
    "estimate_tax": estimate_tax,
    "calculate_order_total": calculate_order_total,
    "calculate_inventory_total": calculate_inventory_total,
}
