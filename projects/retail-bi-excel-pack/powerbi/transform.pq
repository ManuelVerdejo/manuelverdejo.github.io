// Power Query (M) — Retail Executive KPI Pack
// Loads fact_ventas.csv & enforces clean schema, types, and calculated financial columns.

let
    BaseFolder = "C:\data\retail-bi-excel-pack\data\",
    Source = Csv.Document(
        File.Contents(BaseFolder & "fact_ventas.csv"),
        [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
    ),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(PromotedHeaders, {
        {"order_id", Int64.Type},
        {"fecha", type date},
        {"anio", Int64.Type},
        {"mes", type text},
        {"store_id", type text},
        {"region", type text},
        {"sku", type text},
        {"categoria", type text},
        {"unidades", Int64.Type},
        {"precio_unitario_eur", type number},
        {"descuento_pct", type number},
        {"ingreso_neto_eur", type number},
        {"coste_total_eur", type number},
        {"beneficio_bruto_eur", type number},
        {"es_devolucion", Int64.Type}
    }),
    Trimmed = Table.TransformColumns(Typed, {
        {"region", Text.Trim, type text},
        {"categoria", Text.Trim, type text},
        {"sku", Text.Upper, type text}
    }),
    ValidRows = Table.SelectRows(Trimmed, each [order_id] <> null and [ingreso_neto_eur] >= 0),
    AddedMarginPct = Table.AddColumn(
        ValidRows,
        "margen_linea_pct",
        each if [ingreso_neto_eur] > 0 then Number.Round([beneficio_bruto_eur] / [ingreso_neto_eur], 4) else 0,
        type number
    )
in
    AddedMarginPct
