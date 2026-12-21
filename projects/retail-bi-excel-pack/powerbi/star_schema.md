# Power BI Star Schema & Semantic Model Guide

## Schema Overview

```text
                Dim_Calendario (1)
                       |
                       v (*)
Dim_Tiendas (1) ---> Fact_Ventas (*) <--- (1) Dim_Productos
                       ^
                       |
                Dim_Presupuesto (month + region grain)
```

## Table Relationships

| From (1) | To (*) | Key | Cross-Filter |
| :--- | :--- | :--- | :--- |
| `Dim_Calendario` | `Fact_Ventas` | `fecha` | Single (Date -> Fact) |
| `Dim_Calendario` | `Dim_Presupuesto` | `mes` | Single |
| `Dim_Tiendas` | `Fact_Ventas` | `store_id` | Single |
| `Dim_Productos` | `Fact_Ventas` | `sku` | Single |

## Setup Steps in Power BI Desktop
1. Load CSV files from `data/` using [`transform.pq`](transform.pq) (adjust `BaseFolder` parameter).
2. Create `Dim_Calendario` marked as Date Table (`CALENDAR(DATE(2024,1,1), DATE(2025,12,31))`).
3. Paste all 18 measures from [`measures.dax`](measures.dax) into a dedicated `_Medidas` table.
4. Optional Row-Level Security (RLS): create role `Regional_Manager` on `Dim_Tiendas` with filter `[region] = USERNAME()`.
