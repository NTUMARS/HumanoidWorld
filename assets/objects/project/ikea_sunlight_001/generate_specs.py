"""Transcribe the 29 IKEA order lines and audit measured versus estimated values."""
import json
from pathlib import Path

GROUP = Path(__file__).resolve().parent
SOURCE = GROUP / 'source_records.json'
OUT = GROUP / 'specs.json'

# Outer extents in metres. Exact values come from the product page or order;
# estimated secondary extents are marked below in each row's evidence record.
ROWS = {
    4: ('travsport_desk_001', [1.20, .70, .76], 'metal_wood', 'rigid', .97),
    5: ('kallax_shelf_4x4_001', [1.47, .39, 1.465], 'wood', 'rigid', .97),
    6: ('kallax_two_drawer_insert_001', [.33, .37, .33], 'wood', 'rigid', .97),
    7: ('kallax_door_insert_001', [.33, .37, .33], 'wood', 'rigid', .97),
    8: ('stigbygel_swivel_chair_001', [.65, .70, 1.03], 'paper_twine', 'rigid', .97),
    9: ('strandmon_wing_chair_001', [.82, .96, 1.01], 'fabric', 'rigid', .97),
    10: ('raskog_trolley_001', [.38, .28, .61], 'painted_steel', 'rigid', .97),
    11: ('ekrar_hat_stand_001', [.52, .52, 1.69], 'painted_steel', 'rigid', .97),
    12: ('purrpingla_laundry_stand_001', [.205, .44, .57], 'fabric', 'rigid', .95),
    13: ('lohals_jute_rug_001', [.80, 1.50, .006], 'jute', 'rigid', .97),
    14: ('idalinnea_cushion_cover_001', [.50, .50, .015], 'fabric', 'rigid', .90),
    15: ('inner_cushion_pad_001', [.50, .50, .12], 'fabric', 'rigid', .95),
    16: ('stockholm_2025_floor_lamp_001', [.42, .42, 1.59], 'metal_stone', 'rigid', .97),
    17: ('dejsa_table_lamp_001', [.28, .28, .28], 'glass', 'rigid', .96),
    18: ('solhetta_e27_bulb_001', [.06, .06, .11], 'plastic', 'rigid', .45),
    19: ('blodflader_monet_picture_001', [1.18, .035, .78], 'wood_canvas', 'rigid', .97),
    20: ('fjaderharv_lidded_box_001', [.25, .35, .16], 'paperboard', 'rigid', .96),
    21: ('aftonsparv_spaceship_plush_001', [.40, .40, .16], 'polyester', 'deformable', .97),
    22: ('sandbi_ball_plush_001', [.11, .11, .11], 'polyester', 'deformable', .95),
    23: ('dvarghare_bunny_plush_001', [.10, .09, .21], 'polyester', 'deformable', .95),
    24: ('gosig_golden_dog_plush_001', [.23, .40, .25], 'polyester', 'deformable', .96),
    25: ('sandviva_apron_001', [.69, .85, .008], 'fabric', 'rigid', .95),
    26: ('rockan_bathrobe_001', [.68, .08, 1.12], 'fabric', 'rigid', .95),
    27: ('fejka_rosemary_001', [.21, .21, .20], 'plastic', 'rigid', .95),
    28: ('sojabona_pot_9cm_001', [.11, .11, .10], 'ceramic', 'rigid', .97),
    29: ('sansevieria_plant_001', [.25, .25, .53], 'living_plant', 'rigid', .97),
    30: ('sojabona_pot_15cm_001', [.18, .18, .15], 'ceramic', 'rigid', .97),
    31: ('fejka_monstera_001', [.69, .69, .91], 'plastic', 'rigid', .97),
    32: ('sojabona_pot_19cm_001', [.23, .23, .22], 'ceramic', 'rigid', .97),
}
PACK_KG = {4: 36.30, 5: 54.96, 6: 4.50, 7: 2.22, 8: 15., 9: 29.36,
           10: 5.02, 11: 2.93, 12: 1.33, 13: 4.10, 14: .19, 15: .46,
           16: 9.38, 17: 2.13, 18: .08, 19: 5.96, 20: .55, 21: .25,
           22: .05, 23: .04, 24: .20, 25: .28, 26: 1.15, 27: .07,
           28: .42, 29: 1.50, 30: 1.16, 31: 1.02, 32: 2.54}
# Dry contact estimates for contact against a generic finished wooden table.
# IKEA does not publish SKU-specific friction tests.
MU = {'metal_wood': .45, 'wood': .48, 'paper_twine': .60, 'fabric': .65,
      'painted_steel': .40, 'jute': .70, 'metal_stone': .45, 'glass': .30,
      'plastic': .42, 'wood_canvas': .50, 'paperboard': .55,
      'polyester': .75, 'ceramic': .42, 'living_plant': .48}
EST_EXTENTS = {4: 'height set to 0.76 m within IKEA 0.72–1.17 m range',
              11: 'footprint estimated from IKEA image; height measured',
              13: 'thickness estimated; plan dimensions measured',
              14: 'unfilled cover thickness estimated', 15: 'pad thickness estimated',
              16: 'shade footprint estimated; height measured',
              17: 'diameter estimated; height measured',
              18: 'bulb envelope estimated; E27 base measured by standard class',
              21: 'height estimated; diameter measured',
              23: 'width/depth approximate from package; length measured',
              24: 'width/height approximate from package; length measured',
              25: 'thickness estimated; width/length measured',
              26: 'width/depth estimated; length measured',
              27: 'foliage width/height estimated; pot size measured',
              29: 'width based on package envelope; height package length',
              31: 'foliage width/height based on package envelope'}

source = json.loads(SOURCE.read_text())
audit = {p['row']: p for p in source['records']}
products = []
for row, (slug, extents, contact, response, factor) in ROWS.items():
    p = audit[row]
    url = p['url']
    products.append({
        'order_row': row, 'name': p['name'], 'slug': slug,
        'article_number': p['article_number'],
        'ordered_quantity': p['quantity'],
        'source_url': url, 'nominal_outer_size_m': extents,
        'ikea_reported_materials': p['reported_materials'],
        'size_evidence': EST_EXTENTS.get(row, 'IKEA product measurements / order specification'),
        'package_weight_kg': PACK_KG[row],
        'mass_kg': round(PACK_KG[row] * factor, 4),
        'mass_evidence': ('engineering proxy: two-bulb packaged weight × %.2f per bulb; unpackaged bulb not weighed' % factor)
                         if row == 18 else 'engineering proxy: IKEA packaged weight × %.2f; unpackaged product not weighed' % factor,
        'package_weight_source_url': 'https://www.ikea.com/sg/en/p/travsport-table-top-oak-effect-10620453/ and https://www.ikea.com/sg/en/p/travsport-underframe-sit-stand-f-table-tp-el-beige-40620437/' if row == 4 else url,
        'static_friction_estimate': MU[contact],
        'dynamic_friction_estimate': round(MU[contact] * .8, 3),
        'friction_reference': 'https://www.engineeringtoolbox.com/friction-coefficients-d_778.html',
        'friction_evidence': 'material-pair engineering estimate, not an IKEA SKU measurement',
        'contact_material_class': contact,
        'body_type': response,
        'units_per_sale_pack': 2 if row == 18 else 1,
    })
OUT.write_text(json.dumps({'collection': 'ikea_sunlight_001', 'units': 'metre, kilogram',
                           'source_order': 'Sunlight_purchase_orders_IKEA_robot_scene.xlsx',
                           'source_retrieved_at_utc': source['retrieved_at_utc'],
                           'products': products}, ensure_ascii=False, indent=2) + '\n')
print('wrote', OUT, 'products', len(products))
