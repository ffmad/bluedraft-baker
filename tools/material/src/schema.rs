//! A compact machine-readable description for authoring tools.
//! The Rust validator also enforces cross-field and order-dependent rules.
use crate::recipe::{MAX_SEED, RECIPE_FORMAT};
use serde_json::{json, Value};

pub fn id() -> Value {
    json!({"type":"string","pattern":"^[a-z][a-z0-9_-]{0,63}$",
        "description":"Single lowercase identifier. Reserved device names are rejected."})
}
fn number(min: f64, max: f64) -> Value {
    json!({"type":"number","minimum":min,"maximum":max})
}
fn colour() -> Value {
    json!({"type":"string","pattern":"^#[0-9a-fA-F]{6}$","description":"sRGB colour in #rrggbb form"})
}
fn fraction() -> Value {
    number(0., 1.)
}
fn length() -> Value {
    json!({"type":"number","exclusiveMinimum":0,"description":"Millimetres. From tile_mm / 65536 up to tile_mm."})
}
fn nullable(value: Value) -> Value {
    json!({"anyOf":[value,{"type":"null"}]})
}
fn field(name: &str, mut properties: Value, keys: &[&str]) -> Value {
    properties["kind"] = json!({"const":name});
    let required: Vec<&str> = std::iter::once("kind")
        .chain(keys.iter().copied())
        .collect();
    json!({"type":"object","properties":properties,"required":required,"additionalProperties":false})
}

pub fn recipe() -> Value {
    let noise = field(
        "noise",
        json!({
            "scale_mm":length(),"octaves":{"type":"integer","minimum":1,"maximum":8},
            "low":fraction(),"high":fraction(),"warp":fraction(),"terraces":nullable(json!({"type":"integer","minimum":2,"maximum":32})),
            "elongation":nullable(json!({"type":"array","minItems":2,"maxItems":2,"items":number(1.,128.)}))
        }),
        &["scale_mm"],
    );
    let cells = field(
        "cells",
        json!({"scale_mm":length(),"warp":fraction(),"edge_mm":nullable(length()),"edge_variation":fraction(),"edge_wear":fraction()}),
        &["scale_mm"],
    );
    let vein = field(
        "vein",
        json!({"scale_mm":length(),"width_mm":length(),"warp":fraction(),"broken":fraction()}),
        &["scale_mm", "width_mm"],
    );
    let scatter = field(
        "scatter",
        json!({
            "spacing_mm":length(),"diameter_mm":length(),"aspect":number(0.01,1.),
            "angle_deg":nullable(number(-360.,360.)),"spread_deg":number(0.,180.)
        }),
        &["spacing_mm", "diameter_mm"],
    );
    let strand = field(
        "strand",
        json!({"spacing_mm":length(),"length_mm":length(),"width_mm":length(),
        "angle_deg":nullable(number(-360.,360.)),"spread_deg":number(0.,180.),"bend":fraction(),"jaggedness":fraction(),"fork":fraction()
        }),
        &["spacing_mm", "length_mm", "width_mm"],
    );
    let pebble = field("pebble", json!({"roundness":fraction()}), &[]);
    let leaf = field(
        "leaf",
        json!({"bend":fraction(),"curl":fraction(),"tooth":fraction()}),
        &[],
    );
    let imprint = field(
        "imprint",
        json!({"set":id(),"channel":{"enum":["coverage","interior","profile","tone","rim","vein"]}}),
        &["set", "channel"],
    );
    let imprint_set = json!({"type":"object","additionalProperties":false,
      "required":["shape","length_mm","spacing_mm","aspect"],
      "properties":{"separate":{"type":"boolean","description":"Pebble only. Keep neighbouring footprints apart. At most 128 sites per axis."},"shape":{"oneOf":[pebble,leaf]},"spacing_mm":length(),"length_mm":length(),
        "aspect":number(0.12,1.),"density":fraction(),"variation":number(0.,0.95),
        "angle_deg":nullable(number(-360.,360.)),"spread_deg":number(0.,180.)}});
    let timber = field(
        "timber",
        json!({"channel":{"enum":["ground","latewood","pores","ray","fibre","knot","join"]}}),
        &["channel"],
    );
    let stock = json!({"type":"object","additionalProperties":false,"required":["cut","boards","ring_mm","figure_mm","pore_mm"],
      "properties":{"cut":{"enum":["quarter","crown","mixed"]},"boards":{"type":"integer","minimum":1,"maximum":32},"ring_mm":length(),"figure_mm":number(0.,40000.),"pore_mm":length(),"knot_mm":number(0.,28000.),"along_v":{"type":"boolean"}}});
    let yarn = field(
        "yarn",
        json!({"channel":{"enum":["warp","weft","height","filament"]}}),
        &["channel"],
    );
    let loom = json!({"type":"object","additionalProperties":false,"required":["threads","fill","plies","turns","flute"],
          "properties":{"threads":{"type":"integer","minimum":2,"maximum":256,"multipleOf":2},"fill":number(0.15,0.9),"twill":{"type":"boolean"},"plies":{"type":"integer","minimum":1,"maximum":6},"turns":{"type":"integer","minimum":0,"maximum":512},"flute":number(0.,0.22)}});
    let weave = field(
        "weave",
        json!({"pitch_mm":length(),"fill":number(0.05,1.),"strands":{"type":"integer","minimum":1,"maximum":16},"twill":{"type":"boolean"}}),
        &["pitch_mm"],
    );
    let copies = json!({"type":"integer","minimum":2,"maximum":16});
    let layout = json!({"oneOf":[
        field("grid",json!({"copies":copies}),&["copies"]),
        field("hex",json!({"copies":copies,"variant":{"type":"integer","minimum":0,"maximum":4294967295u64},"quarter_turns":{"type":"boolean"}}),&["copies"])
    ], "description":"Optional repeating source. Physical tile_mm covers the whole sheet. Each source is tile_mm / copies across. Omit to grow procedural fields without patch blending."});
    let uniform = field("uniform", json!({}), &[]);
    let weather = json!({"type":"object","additionalProperties":false,
         "required":["feature","low_mm","high_mm"],
         "properties":{"feature":{"enum":["height","hollow","ridge","slope"]},"low_mm":{"type":"number"},"high_mm":{"type":"number"},"radius_mm":nullable(length())},
         "description":"Gate coverage from relief accumulated before the first weathered layer. All features except height need radius_mm up to half the source tile."});
    let layer = json!({
        "type":"object","required":["id","field"],"additionalProperties":false,
        "properties":{
            "id":id(),"field_key":nullable(id()),"mask":nullable(id()),"invert_mask":{"type":"boolean"},
            "cutouts":{"type":"array","items":id(),"uniqueItems":true,"description":"Suppress this layer wherever these earlier layers cover it."},
            "opacity":fraction(),"albedo":nullable(colour()),"roughness":nullable(fraction()),"metallic":nullable(fraction()),
            "relief_mm":{"type":"number","description":"Signed displacement in millimetres, at most one tile in magnitude."},
            "weather":nullable(weather),"field":{"oneOf":[noise,cells,vein,scatter,strand,weave,yarn,imprint,timber,uniform]}
        }
    });
    json!({
        "$schema":"https://json-schema.org/draft/2020-12/schema",
        "title":"BlueDraft material recipe v1",
        "description":"Ordered bottom to top. A layer mask must reference an earlier id. Run check to validate field sizes, dependencies, ranges and tile periods.",
        "type":"object","additionalProperties":false,
        "required":["format","version","name","tile_mm","seed","resolution","base","layers"],
        "properties":{
            "math":{"enum":["native","portable-v1"]},"format":{"const":RECIPE_FORMAT},"version":{"const":1},"name":id(),
            "tile_mm":number(0.01,100000.),"seed":{"type":"integer","minimum":0,"maximum":MAX_SEED},
            "resolution":{"type":"integer","minimum":16,"maximum":4096},
            "base":{"type":"object","properties":{"albedo":colour(),"roughness":fraction(),"metallic":fraction()},"additionalProperties":false,"required":["albedo","roughness"]},
            "imprints":{"type":"object","propertyNames":id(),"maxProperties":12,"additionalProperties":imprint_set},
            "loom":nullable(loom),"timber":nullable(stock),"layout":nullable(layout),
            "layers":{"type":"array","items":layer,"maxItems":32}
        }
    })
}
