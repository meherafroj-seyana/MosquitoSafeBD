"""
storage.py
==========
MosquitoSafe BD - shared CSV storage for the parts that change at run time.

    data/hospitals.csv   beds, specialist, stock  (edited by hospital staff)
    data/orders.csv      citizen medicine orders  (created by citizens, fulfilled by staff)

Both the Streamlit app and the FastAPI server use these functions, so they
always see the same state.  Writes go to a temporary file first and are then
swapped in with os.replace, so a reader never sees a half-written file.
"""

import os
import tempfile
import threading
from datetime import datetime

import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

ITEMS = {                       # order item -> stock column in hospitals.csv
    "oral": "Oral_Stock",
    "saline": "Saline_Stock",
    "injection": "Injection_Stock",
}
ORDER_COLUMNS = ["Order_ID", "Created_At", "Hospital_ID", "Item", "Quantity",
                 "Customer_Name", "Contact", "Status", "Updated_At"]
ORDER_STATUSES = ["Pending", "Fulfilled", "Rejected"]

_lock = threading.Lock()        # one writer at a time inside a process


class StorageError(ValueError):
    """A request that cannot be applied (bad value, not enough stock...)."""


class NotFoundError(StorageError):
    """Unknown hospital or order ID."""


def _path(name, data_dir):
    return os.path.join(data_dir or DATA_DIR, name)


def _atomic_write(df, path):
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
    os.close(fd)
    try:
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _now():
    return datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Hospitals
# ---------------------------------------------------------------------------
def load_hospitals(data_dir=None):
    h = pd.read_csv(_path("hospitals.csv", data_dir))
    h["Has_Specialist"] = h["Has_Specialist"].astype(str).str.lower().isin(["true", "1", "yes"])
    return h


def save_hospitals(df, data_dir=None):
    _atomic_write(df, _path("hospitals.csv", data_dir))


def get_hospital(hospital_id, data_dir=None):
    h = load_hospitals(data_dir)
    row = h[h["Hospital_ID"] == hospital_id]
    if row.empty:
        raise NotFoundError(f"Unknown hospital {hospital_id}")
    return row.iloc[0].to_dict()


def update_hospital(hospital_id, beds=None, has_specialist=None,
                    oral_stock=None, saline_stock=None, injection_stock=None,
                    data_dir=None):
    """Change any subset of a hospital's capacity fields; returns the new record."""
    changes = {
        "Available_Beds": beds, "Has_Specialist": has_specialist,
        "Oral_Stock": oral_stock, "Saline_Stock": saline_stock,
        "Injection_Stock": injection_stock,
    }
    for col, val in changes.items():
        if val is not None and col != "Has_Specialist" and int(val) < 0:
            raise StorageError(f"{col} cannot be negative")
    with _lock:
        h = load_hospitals(data_dir)
        mask = h["Hospital_ID"] == hospital_id
        if not mask.any():
            raise NotFoundError(f"Unknown hospital {hospital_id}")
        for col, val in changes.items():
            if val is not None:
                h.loc[mask, col] = bool(val) if col == "Has_Specialist" else int(val)
        save_hospitals(h, data_dir)
        return h[mask].iloc[0].to_dict()


# ---------------------------------------------------------------------------
# Orders
# ---------------------------------------------------------------------------
def load_orders(data_dir=None):
    path = _path("orders.csv", data_dir)
    if not os.path.exists(path):
        return pd.DataFrame(columns=ORDER_COLUMNS)
    return pd.read_csv(path, dtype={"Contact": str}, keep_default_na=False)


def create_order(hospital_id, item, quantity, customer_name, contact="", data_dir=None):
    """Add a Pending order.  Stock is only taken when staff fulfil it."""
    if item not in ITEMS:
        raise StorageError(f"Unknown item {item!r}; choose one of {list(ITEMS)}")
    if int(quantity) <= 0:
        raise StorageError("Quantity must be at least 1")
    if not str(customer_name).strip():
        raise StorageError("Customer name is required")
    with _lock:
        hospital = get_hospital(hospital_id, data_dir)
        if int(quantity) > int(hospital[ITEMS[item]]):
            raise StorageError(
                f"{hospital_id} has only {hospital[ITEMS[item]]} {item} in stock")
        orders = load_orders(data_dir)
        next_id = 1 if orders.empty else int(orders["Order_ID"].astype(int).max()) + 1
        now = _now()
        record = {
            "Order_ID": next_id, "Created_At": now, "Hospital_ID": hospital_id,
            "Item": item, "Quantity": int(quantity),
            "Customer_Name": str(customer_name).strip(), "Contact": str(contact).strip(),
            "Status": "Pending", "Updated_At": now,
        }
        orders = pd.concat([orders, pd.DataFrame([record])], ignore_index=True)
        _atomic_write(orders[ORDER_COLUMNS], _path("orders.csv", data_dir))
        return record


def set_order_status(order_id, status, data_dir=None):
    """
    Pending -> Fulfilled takes the quantity out of the hospital's stock
    (fails if there is not enough).  Pending -> Rejected changes nothing else.
    Only Pending orders can change.
    """
    if status not in ("Fulfilled", "Rejected"):
        raise StorageError("Status must be 'Fulfilled' or 'Rejected'")
    with _lock:
        orders = load_orders(data_dir)
        mask = orders["Order_ID"].astype(int) == int(order_id)
        if not mask.any():
            raise NotFoundError(f"Unknown order {order_id}")
        order = orders[mask].iloc[0]
        if order["Status"] != "Pending":
            raise StorageError(f"Order {order_id} is already {order['Status']}")

        if status == "Fulfilled":
            h = load_hospitals(data_dir)
            hmask = h["Hospital_ID"] == order["Hospital_ID"]
            col = ITEMS[order["Item"]]
            stock = int(h.loc[hmask, col].iloc[0])
            if stock < int(order["Quantity"]):
                raise StorageError(f"Not enough stock: {stock} {order['Item']} left")
            h.loc[hmask, col] = stock - int(order["Quantity"])
            save_hospitals(h, data_dir)

        orders.loc[mask, "Status"] = status
        orders.loc[mask, "Updated_At"] = _now()
        _atomic_write(orders[ORDER_COLUMNS], _path("orders.csv", data_dir))
        return orders[mask].iloc[0].to_dict()
