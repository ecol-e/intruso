from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Archetype:
    id: str
    label: str
    definition: str
    products_weight: int        # percentage, sums to 100 with functions + independence
    functions_weight: int
    independence_weight: int
    products_logic: str
    products_accept: str
    products_review: str
    products_reject: str
    functions_logic: str
    functions_accept: str
    functions_review: str
    functions_reject: str
    reference_only: bool = False   # True for P1 — flag as non-comparable


@dataclass
class ArchetypeResult:
    archetype_id: str
    archetype_label: str
    confidence: str             # high | medium | low
    reasoning: str
    archetype: Optional[Archetype] = None


def archetype_context_block(a: Archetype) -> str:
    """Text block injected into the analysis system prompt after classification."""
    return (
        f"## TP Archetype: {a.id} — {a.label}\n\n"
        f"{a.definition}\n"
        f"Pillar weights: Products {a.products_weight}% · "
        f"Functions {a.functions_weight}% · Independence {a.independence_weight}%\n\n"
        f"### Products / Sector Purity — archetype signals\n"
        f"{a.products_logic}\n"
        f"ACCEPT: {a.products_accept}\n"
        f"REVIEW (ambiguous): {a.products_review}\n"
        f"REJECT: {a.products_reject}\n\n"
        f"### Functions / Business Model — archetype signals\n"
        f"{a.functions_logic}\n"
        f"ACCEPT: {a.functions_accept}\n"
        f"REVIEW (ambiguous): {a.functions_review}\n"
        f"REJECT: {a.functions_reject}"
    )


# Numeric value (0–100) for each possible dimension score label, used for weighted scoring.
SCORE_NUMERIC: dict[str, int] = {
    # five_level — Sector Purity
    "Exclusive": 100, "Predominantly": 75, "Mixed": 50, "Diversified": 25, "Off-target": 0,
    # five_level — Business Model
    "Pure direct": 100, "Mostly direct": 75, "Hybrid": 50,
    "Intermediated": 25, "Asset-light / no production": 0,
    # four_level — Corporate Independence
    "Independent": 100, "Operationally autonomous": 66, "Ambiguous": 33, "Captive": 0,
    "Unknown": 0,
}


def compute_weighted_score(
    dim1_score: str,    # Sector Purity
    dim2_score: str,    # Business Model
    dim3_score: str,    # Corporate Independence
    archetype: Archetype,
) -> int:
    n1 = SCORE_NUMERIC.get(dim1_score, 0)
    n2 = SCORE_NUMERIC.get(dim2_score, 0)
    n3 = SCORE_NUMERIC.get(dim3_score, 0)
    w1, w2, w3 = archetype.products_weight, archetype.functions_weight, archetype.independence_weight
    total = w1 + w2 + w3
    if total == 0:
        return 0
    return round((n1 * w1 + n2 * w2 + n3 * w3) / total)


ARCHETYPES: dict[str, Archetype] = {
    "M1": Archetype(
        id="M1", label="Full-Fledged Manufacturer",
        definition=(
            "Owns the manufacturing process end-to-end and bears entrepreneurial risk. "
            "Typically owns or controls product IP, R&D, raw materials sourcing, production planning, "
            "marketing, and after-sales. Sells to third-party customers or to related distributors on a buy-sell basis."
        ),
        products_weight=40, functions_weight=40, independence_weight=20,
        products_logic=(
            "Product type is critical: it determines production cycle, plant layout, capex intensity, "
            "raw materials, and value chain. Comparables must share the same industrial category and, "
            "ideally, the same sub-segment."
        ),
        products_accept=(
            "Branded consumer goods (apparel, footwear, furniture, appliances); industrial machinery and equipment; "
            "automotive components produced to own design; pharmaceutical or chemical specialties produced on own "
            "formulation; food & beverage products under own brand"
        ),
        products_review=(
            "Mixed own-brand and private-label output (check revenue mix); "
            "companies that also distribute purchased finished goods (verify share)"
        ),
        products_reject=(
            "Pure traders or distributors with no production; service-only companies; "
            "companies producing only intermediate goods on customer specs (those are contract manufacturers)"
        ),
        functions_logic=(
            "Look for evidence of full functional autonomy: own R&D, own brand, own commercial network, "
            "own production planning, ownership of inventories and receivables."
        ),
        functions_accept=(
            "Website shows own product catalogue with branded SKUs; sections on R&D, innovation, design, patents; "
            "own commercial/sales network, dealer locator, export markets; marketing campaigns, trade fair "
            "participation under own name; capex, plants, employees in production disclosed"
        ),
        functions_review=(
            "Production sites disclosed but no R&D narrative; "
            "strong brand but unclear whether IP is owned or licensed"
        ),
        functions_reject=(
            "Mentions of 'we produce on behalf of', 'private label only', 'OEM partner'; "
            "no commercial function (no sales team, no client-facing content); "
            "pure assembly of customer-supplied components"
        ),
    ),
    "M2": Archetype(
        id="M2", label="Licensed Manufacturer",
        definition=(
            "Manufactures and sells products using IP (brand, technology, know-how) licensed from a related party "
            "against a royalty. Bears most operational risks but not the IP-related entrepreneurial risk."
        ),
        products_weight=35, functions_weight=45, independence_weight=20,
        products_logic=(
            "Same product/industrial logic as the full-fledged manufacturer: production cycle and capex are the "
            "drivers. The licensing element is a functional, not a product, distinction."
        ),
        products_accept=(
            "Branded products manufactured under licence agreements; industrial goods produced under technology "
            "licence; consumer products under franchised/licensed brands"
        ),
        products_review="Mix of licensed and own-brand output",
        products_reject=(
            "Pure contract manufacturing with no brand presence; "
            "distributors of finished licensed goods (no production)"
        ),
        functions_logic=(
            "Distinguishing feature is the royalty outflow and the absence of full IP ownership. "
            "Functional profile otherwise resembles a full-fledged manufacturer."
        ),
        functions_accept=(
            "Explicit reference to licence agreements, royalties, master franchisor; "
            "own commercial network and inventories; marketing executed locally under licensed brand guidelines"
        ),
        functions_review="Unclear whether IP is owned, co-owned or licensed",
        functions_reject=(
            "Full ownership of brand and patents (that is a full-fledged manufacturer); "
            "toll/contract setups with no IP usage"
        ),
    ),
    "M3": Archetype(
        id="M3", label="Contract Manufacturer",
        definition=(
            "Produces goods on behalf of a principal that owns the raw materials specifications, the product design, "
            "and usually the customer relationship. The CM owns raw materials and bears limited inventory risk. "
            "Typically remunerated on a cost-plus basis."
        ),
        products_weight=35, functions_weight=50, independence_weight=15,
        products_logic=(
            "Industrial sub-segment still matters because production technology drives the cost base. "
            "However, branding and product positioning are irrelevant: comparables can produce different "
            "end-products as long as the manufacturing process is similar."
        ),
        products_accept=(
            "Electronic Manufacturing Services (EMS); pharmaceutical CMO/CDMO; private-label food & beverage "
            "producers; plastic injection or metal stamping job-shops; textile and apparel manufacturers "
            "producing for fashion houses"
        ),
        products_review="Producers with a marginal own-brand line (check share of revenue)",
        products_reject=(
            "Branded full-fledged manufacturers with own R&D and marketing; "
            "pure design or engineering firms without production"
        ),
        functions_logic=(
            "The functional pattern is the key discriminant: no marketing, no commercial risk, "
            "few or no own brands, customer concentration on principals."
        ),
        functions_accept=(
            "Site presents 'manufacturing solutions', 'partner of choice', 'OEM/ODM' positioning; "
            "capability pages (machinery list, certifications, capacity, lead times); no B2C catalogue; "
            "client logos shown (often few large clients); mentions of NDAs, customer specs, quality systems (ISO/IATF/GMP)"
        ),
        functions_review="Some private-label and some own-brand activity; direct sales channel exists but is residual",
        functions_reject=(
            "Own consumer brand with marketing campaigns; dealer/distributor network selling under own brand; "
            "own R&D department developing proprietary products"
        ),
    ),
    "M4": Archetype(
        id="M4", label="Toll Manufacturer",
        definition=(
            "Performs manufacturing operations on raw materials owned by the principal. "
            "Title to raw materials and finished goods stays with the principal. "
            "Remuneration is a processing fee, typically cost-plus on conversion costs only."
        ),
        products_weight=25, functions_weight=60, independence_weight=15,
        products_logic=(
            "Product type matters only insofar as it identifies the conversion technology. "
            "Comparables are searched by process (e.g., chemical synthesis, metal machining) rather than by end-product."
        ),
        products_accept=(
            "Chemical and pharmaceutical toll processors; metalworking job-shops working on "
            "customer-supplied materials; food co-packers tolling for branded principals"
        ),
        products_review="Operators that occasionally buy and resell input materials",
        products_reject=(
            "Any operator that takes title to raw materials as a rule; "
            "branded manufacturers and full-fledged contract manufacturers"
        ),
        functions_logic=(
            "Toll manufacturers are capital- and labour-light on the input side. "
            "The tell-tale signal is the absence of any procurement or inventory function for the raw materials processed."
        ),
        functions_accept=(
            "Site explicitly mentions 'toll manufacturing', 'lavorazione conto terzi', 'façon'; "
            "service-style pricing (per kilo, per hour, per batch); no raw material sourcing function described; "
            "industrial certifications without commercial/brand presence"
        ),
        functions_review="Mixed toll and contract manufacturing offerings",
        functions_reject=(
            "Operators who buy raw materials and sell finished goods; "
            "companies with own brands or significant marketing function"
        ),
    ),
    "D1": Archetype(
        id="D1", label="Fully-Fledged Distributor",
        definition=(
            "Buys finished products from suppliers and resells them at own risk and account. "
            "Owns inventories, receivables, marketing function and customer relationships. "
            "Typically remunerated by margin (operating margin on sales / Berry ratio)."
        ),
        products_weight=15, functions_weight=60, independence_weight=25,
        products_logic=(
            "Product nature is largely irrelevant: the distribution function does not change materially whether "
            "one resells shoes, hardware tools or industrial pumps. Product matters only when specificity drives "
            "the cost structure (e.g., temperature-controlled logistics, regulated goods)."
        ),
        products_accept=(
            "Any tangible goods resold B2B or B2C; branded or unbranded products distributed under supplier brand; "
            "multi-brand distributors with broad catalogues"
        ),
        products_review=(
            "Distributors in heavily regulated segments (pharma, defence) only if the test party operates similarly; "
            "distributors that also assemble or kit products"
        ),
        products_reject="Pure manufacturers; pure service providers; agents (no title to goods)",
        functions_logic=(
            "Look for the full set of commercial functions: marketing, sales, inventory management, after-sales, "
            "credit risk on customers. Distinguish from LRD by the presence of strategic functions "
            "(pricing power, marketing budget)."
        ),
        functions_accept=(
            "Catalogue of branded products with own sales narrative; logistics/warehouse pages, fleet, delivery times; "
            "own marketing and promotional activity; multiple suppliers (low principal concentration); "
            "own customer base (dealers, retailers, end-users)"
        ),
        functions_review=(
            "Single-supplier distributor (verify whether independent or captive); "
            "distributor with light marketing (could be wholesaler)"
        ),
        functions_reject=(
            "Site frames the company as an agent or representative; "
            "pure manufacturing with no resale; no marketing, no customer-facing brand work (likely wholesaler/LRD)"
        ),
    ),
    "D2": Archetype(
        id="D2", label="Limited Risk Distributor",
        definition=(
            "Buys and resells finished goods but operates under significant commercial direction of the principal: "
            "limited price-setting autonomy, limited inventory and credit risk, thin marketing budget. "
            "Usually guaranteed a stable, low operating margin."
        ),
        products_weight=10, functions_weight=65, independence_weight=25,
        products_logic="Product type is essentially irrelevant; comparability is driven entirely by the functional and risk profile.",
        products_accept="Any product category, provided functional profile matches",
        products_review="Mixed activity (some LRD, some FFD lines)",
        products_reject="Pure manufacturing, pure agency, pure service",
        functions_logic=(
            "The LRD is functionally a buy-sell distributor but with stripped-down risks. Hard to spot from a website "
            "alone; flag candidates as 'verify with financial profile' (stable low EBIT margin, no losses)."
        ),
        functions_accept=(
            "Website describes the company as 'local sales arm', 'subsidiary of', 'official branch' of a group; "
            "catalogue limited to group's own brands (no third-party brands); limited marketing content, no pricing or promotions"
        ),
        functions_review="Independent-looking distributor (may still be LRD by contract): cross-check with financials",
        functions_reject=(
            "Strong own marketing, multiple unrelated brands distributed, broad supplier base; "
            "agency model (no title to goods)"
        ),
    ),
    "D3": Archetype(
        id="D3", label="Commissionaire",
        definition=(
            "Sells goods in its own name but on behalf of the principal. "
            "Title to goods does not pass to the commissionaire. Remunerated by commission. "
            "Civil-law concept (typical of France, Italy, Belgium)."
        ),
        products_weight=10, functions_weight=65, independence_weight=25,
        products_logic="Product type irrelevant; functional and contractual nature drive comparability.",
        products_accept="Any product category, provided commissionaire function matches",
        products_review="Hybrid arrangements (part buy-sell, part commission)",
        products_reject="Pure buy-sell distributors and agents",
        functions_logic=(
            "Commissionaire is rarely advertised as such on websites. Treat as a sub-category to be confirmed "
            "via contractual evidence; functional signals are similar to LRD."
        ),
        functions_accept="References to acting in own name on behalf of principal; group-only product range, no proprietary marketing",
        functions_review="Most cases require contract review; flag for human check",
        functions_reject="Title to goods clearly with the entity (buy-sell); pure agency (sales in principal's name)",
    ),
    "D4": Archetype(
        id="D4", label="Sales Agent",
        definition=(
            "Procures customers for the principal but does not take title to goods or invoice the end customer. "
            "Remunerated by commission on sales generated."
        ),
        products_weight=10, functions_weight=65, independence_weight=25,
        products_logic="Product type irrelevant. Functional and contractual nature drive comparability.",
        products_accept="Any category, provided the agency function is genuine",
        products_review="Mixed activity (agency + distribution)",
        products_reject="Buy-sell distributors, commissionaires, manufacturers",
        functions_logic=(
            "Agents do not invoice end customers and do not bear inventory risk. "
            "The function is much lighter than a distributor."
        ),
        functions_accept=(
            "Site explicitly mentions 'sales representation', 'commercial agency', 'agente di commercio'; "
            "portfolio of represented brands without resale narrative; no warehouse, no logistics function"
        ),
        functions_review="Sites describing 'business development' services (may be agency or marketing services)",
        functions_reject="Catalogues priced and sold directly to customers; inventory or warehouse functions",
    ),
    "D5": Archetype(
        id="D5", label="Wholesaler",
        definition=(
            "Buys finished products in bulk from manufacturers or importers and resells to retailers or other businesses. "
            "Typically broad supplier base, large warehouses, B2B sales channels, little marketing to end consumers."
        ),
        products_weight=15, functions_weight=60, independence_weight=25,
        products_logic=(
            "Product nature is mostly irrelevant. Some specificity may matter for highly regulated or perishable goods "
            "(cold chain, pharma) where logistics is integral to the function."
        ),
        products_accept=(
            "Multi-brand B2B catalogues (industrial supplies, HORECA, building materials); "
            "pharma and food wholesalers (with care for regulatory peculiarities)"
        ),
        products_review="Wholesalers also operating retail outlets (cash & carry, hybrid models)",
        products_reject="Pure retailers selling to end consumers; manufacturers",
        functions_logic=(
            "Distinguish from retailer (no physical store/e-commerce to end consumers) and from distributor "
            "(broader supplier portfolio, less marketing function, no exclusivity)."
        ),
        functions_accept=(
            "B2B login areas, dealer/reseller registration; large warehouses, fleets, logistics hubs; "
            "catalogue addressed to professionals, often with VAT-required registration; broad multi-brand product range"
        ),
        functions_review="Wholesalers with hybrid B2C channels (some retail)",
        functions_reject=(
            "B2C web-shops with consumer pricing; stores directed at end consumers; "
            "single-brand exclusive distribution (likely a distributor)"
        ),
    ),
    "D6": Archetype(
        id="D6", label="Retailer",
        definition=(
            "Sells finished goods directly to end consumers, through physical stores, online channels or both. "
            "Bears full commercial and inventory risk on the retail margin."
        ),
        products_weight=15, functions_weight=60, independence_weight=25,
        products_logic=(
            "Product nature largely irrelevant: retailing shoes, furniture or food does not materially change "
            "the function. Specificities apply only where the product drives the cost base "
            "(fresh food, jewellery, regulated goods)."
        ),
        products_accept=(
            "Any B2C product, mono- or multi-brand; specialised retailers (electronics, fashion, DIY, furniture); "
            "online-only retailers (pure e-commerce)"
        ),
        products_review="Retailers that also wholesale a portion of revenue",
        products_reject="Wholesalers and distributors; manufacturers selling only via third parties",
        functions_logic=(
            "Look for direct consumer-facing presence: physical stores, e-commerce with B2C pricing, "
            "loyalty programmes, consumer marketing."
        ),
        functions_accept=(
            "Store locator, opening hours, consumer e-commerce; consumer marketing campaigns, loyalty programmes; "
            "returns and consumer protection policies under retail law; end-consumer reviews and ratings"
        ),
        functions_review="Retailers with strong B2B sales arm",
        functions_reject="B2B-only catalogues; sites that distribute only to other resellers",
    ),
    "S1": Archetype(
        id="S1", label="Low Value-Adding Services Provider",
        definition=(
            "Provides supportive, routine, non-core services within a group (e.g., back-office, accounting, HR, "
            "IT support). Defined under OECD Chapter VII with a 5% mark-up safe harbour. "
            "Typically remunerated cost-plus on a narrow cost base."
        ),
        products_weight=5, functions_weight=70, independence_weight=25,
        products_logic=(
            "There is no 'product'. The model should evaluate the service offering: "
            "routine back-office activities, no unique contribution, no significant risk."
        ),
        products_accept=(
            "Accounting and bookkeeping services; payroll and HR administration; "
            "IT helpdesk and infrastructure support; general administrative services; "
            "procurement assistance (non-strategic); internal training, communications support"
        ),
        products_review="Providers offering some advisory or consulting (verify whether routine)",
        products_reject=(
            "High-value advisory, strategic consulting, R&D; sale of own software products; "
            "service providers bearing market or product risk"
        ),
        functions_logic=(
            "Functional pattern: limited functional intensity, no decision-making for the principal, "
            "no entrepreneurial risk."
        ),
        functions_accept=(
            "Sites describing 'shared service centre', 'back office', 'business process outsourcing'; "
            "industrialised service delivery (SLA, standard processes); few or no client-facing brand functions"
        ),
        functions_review="Mix of LVAS and high value-added work",
        functions_reject="Knowledge-intensive consulting positioning; own product or platform sales",
    ),
    "S2": Archetype(
        id="S2", label="High Value-Adding / Knowledge-Intensive Services",
        definition=(
            "Provides services that contribute materially to the group's value chain: engineering, design, "
            "consulting, marketing strategy, financial advisory. Bears more risk than LVAS and typically "
            "generates higher mark-ups."
        ),
        products_weight=5, functions_weight=70, independence_weight=25,
        products_logic=(
            "Service nature matters because comparables should share the same professional domain "
            "(engineering vs marketing vs financial advisory). Cross-sector comparison rarely works."
        ),
        products_accept=(
            "Engineering and design firms; strategy and management consulting; marketing and creative agencies; "
            "financial advisory firms; specialist IT consulting (cybersecurity, ERP implementation)"
        ),
        products_review="Providers crossing several professional domains",
        products_reject="LVAS back-office providers; manufacturers and distributors",
        functions_logic=(
            "Functional intensity is high, often based on qualified personnel and proprietary methodologies. "
            "The website usually showcases case studies, methodologies and senior credentials."
        ),
        functions_accept=(
            "Service pages with methodologies, case studies, sectors; team/partners pages with senior credentials; "
            "thought leadership and content marketing"
        ),
        functions_review="Mix of advisory and routine back-office",
        functions_reject="Pure shared service centre positioning; tangible product offering",
    ),
    "S3": Archetype(
        id="S3", label="Procurement Company / Procurement CoE",
        definition=(
            "Centralised purchasing entity that negotiates supply contracts on behalf of group companies. "
            "May act on commission (no title to goods) or buy-and-resell. Functions include supplier scouting, "
            "negotiation, quality control, logistics coordination."
        ),
        products_weight=20, functions_weight=60, independence_weight=20,
        products_logic=(
            "Product specificity matters because purchasing electronic components differs from purchasing fabrics "
            "or food. Comparables should operate in similar supplier ecosystems."
        ),
        products_accept=(
            "Industrial procurement (mechanical, electronic components); commodities sourcing (food, raw materials); "
            "trading houses acting as buying offices"
        ),
        products_review="Procurement companies that also distribute or resell extensively",
        products_reject="Pure logistics or freight forwarders; service providers without procurement function",
        functions_logic=(
            "Two flavours to keep separate: commission-based (no inventory risk) and buy-sell "
            "(takes title and re-invoices group companies). The two map to different comparable sets and PLIs."
        ),
        functions_accept=(
            "Sites describing sourcing offices, buying houses, supplier scouting; "
            "quality control and logistics coordination services; industrial relationships disclosed (supplier portfolios)"
        ),
        functions_review="Buy-sell vs commission model unclear from site (flag for verification)",
        functions_reject="Pure distributors with end-customer relationships; pure logistics or freight forwarders",
    ),
    "S4": Archetype(
        id="S4", label="Contract R&D Service Provider",
        definition=(
            "Performs research and development activities on behalf of a related principal that owns the resulting "
            "IP and bears the development risk. Remunerated typically cost-plus on R&D costs."
        ),
        products_weight=20, functions_weight=60, independence_weight=20,
        products_logic=(
            "Domain specificity matters: pharma R&D, software development, mechanical engineering R&D are not "
            "interchangeable. Match by R&D field."
        ),
        products_accept=(
            "CROs (Contract Research Organisations) in pharma; engineering R&D centres in automotive or aerospace; "
            "software development centres (own no product); industrial research centres operating on customer briefs"
        ),
        products_review="Centres that retain partial IP ownership",
        products_reject="Full-fledged manufacturers with proprietary R&D; software product companies (own product)",
        functions_logic=(
            "Key signals: project work under customer brief, no own product, no marketing of outcomes, "
            "frequent reference to NDAs and joint development."
        ),
        functions_accept=(
            "Sites describing 'contract research', 'engineering services on customer brief'; "
            "capability pages (labs, equipment, staff qualifications); no own products or platforms on sale; "
            "references to customer-owned IP, confidentiality"
        ),
        functions_review="Centres developing also own products as a side activity",
        functions_reject="Own product portfolio for sale; marketing function aimed at end users",
    ),
    "P1": Archetype(
        id="P1", label="Principal / IP Owner",
        definition=(
            "Owns the strategic IP, designs the business strategy and bears the residual entrepreneurial risk. "
            "COUNTER-PATTERN: classify companies here to flag them as non-comparable in TP benchmarking. "
            "Rarely the tested party (it is the residual claimant)."
        ),
        products_weight=0, functions_weight=0, independence_weight=0,
        products_logic="Listed as a counter-pattern to teach the model what NOT to accept as a comparable.",
        products_accept="(Not applicable — P1 is excluded from comparable searches)",
        products_review="(Not applicable)",
        products_reject="Any company with high IP intensity, broad brand portfolio, central strategic role",
        functions_logic="Identify principals by the breadth of strategic functions: global brand management, group-wide R&D, capital allocation, M&A activity.",
        functions_accept="(Reference profile — do not include as comparable)",
        functions_review="(Not applicable)",
        functions_reject="Group holding companies; global brand owners with central R&D and marketing; entities reporting consolidated group results",
        reference_only=True,
    ),
}


def build_classification_prompt() -> str:
    lines = []
    for a in ARCHETYPES.values():
        tag = " *** COUNTER-PATTERN — flag as non-comparable ***" if a.reference_only else ""
        lines.append(f"- {a.id} ({a.label}){tag}: {a.definition[:220]}")

    return (
        "You are a transfer pricing expert classifying companies for TP benchmarking purposes.\n\n"
        "Given a company's website content and AI-generated summary, identify the TP entity archetype that "
        "best describes it.\n\n"
        "Available archetypes:\n"
        + "\n".join(lines)
        + "\n\n"
        "Return ONLY a valid JSON object — no markdown, no explanation outside the JSON:\n"
        "{\n"
        '  "archetype_id": "<M1|M2|M3|M4|D1|D2|D3|D4|D5|D6|S1|S2|S3|S4|P1>",\n'
        '  "archetype_label": "<full label>",\n'
        '  "confidence": "<high|medium|low>",\n'
        '  "reasoning": "<2-3 sentences citing the strongest signals from the website or summary>"\n'
        "}\n\n"
        "Rules:\n"
        "- Classify as P1 if the company is clearly a group holding company or global IP/brand owner — "
        "it will be flagged non-comparable.\n"
        "- If the company matches multiple archetypes, pick the closest and set confidence=low.\n"
        "- confidence=high only when 3+ strong ACCEPT signals are unambiguously present."
    )
