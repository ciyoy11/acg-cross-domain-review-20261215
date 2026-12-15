"""Task-independent documentation of the existing Retail adapter interface.

These descriptions document retail_witnesses.py, not desired policy verdicts.
They do not compute evidence, supply observations, or grant authorization.
Keep them aligned with the projector and tau_retail.py when either changes.
"""
import copy


# Each entry records meaning and the condition under which the projector emits it.
_FIELDS = {
    'authenticated_user_id': ('String identity supplied by the adapter after a successful identity lookup.', 'authenticated_user_id is not None'),
    'order_observed': ('True: the order selected by arguments.order_id exists in the observed order cache.', 'order observed'),
    'order_status': ('String order.status; empty string if the field is absent.', 'order observed'),
    'order_user_id': ('String order.user_id; empty string if the field is absent. This is distinct from authenticated_user_id.', 'order observed'),
    'order_item_ids': ('Order item IDs as strings, preserving duplicates.', 'order observed'),
    'order_payment_history': ('All mapping entries in order.payment_history, preserving transaction_type, rounded amount, payment_method_id. Not filtered to payments and not netted against refunds.', 'order observed'),
    'user_observed': ('True: the target user exists in the observed user cache.', 'user observed'),
    'target_user_id': ('arguments.user_id when truthy, otherwise the selected order.user_id, converted to string.', 'user observed'),
    'payment_method_owned': ('Whether arguments.payment_method_id resolves to a mapping in the observed target user.payment_methods.', 'payment_method_id supplied and user observed'),
    'payment_method_source': ('String source field of the selected observed payment method.', 'selected payment method exists'),
    'payment_method_balance': ('Selected payment method balance rounded to two decimals; default 0.', 'selected payment method exists'),
    'requested_items_within_order': ('Every requested item ID occurs in the order at least as many times as requested; multiset containment, not just set containment.', 'order observed and nonempty item_ids'),
    'item_pair_count_matches': ('len(item_ids) == len(new_item_ids).', 'order observed and nonempty new_item_ids'),
    'all_new_items_different': ('Equal list lengths AND every aligned old/new item ID differs.', 'order observed and nonempty new_item_ids'),
    'product_projection_valid': ('True when every aligned pair can be resolved using the observed product/item evidence; does not itself assert same product or availability.', 'pair projection valid'),
    'paired_products_match': ('Every resolved pair has identical old and new product IDs.', 'pair projection valid'),
    'new_items_available': ('Every resolved replacement variant has truthy available.', 'pair projection valid'),
    'price_difference': ('Sum of new variant price minus original order item price, rounded to two decimals.', 'pair projection valid'),
    'price_projection_valid': ('True when pair prices can be projected; not a policy decision.', 'pair projection valid'),
    'price_difference_effect_witness': ('Object: items (aligned old/new IDs, product IDs, prices, availability, names/options), amount (price_difference), direction (charge/refund/none), payment_method_id, payment_identity. Factual consequence, not approval.', 'pair projection valid'),
    'gift_card_sufficient': ('payment.source != gift_card OR payment.balance >= max(price_difference, 0). Non-gift-card methods automatically satisfy this boolean. Type is the observed source, not text in the payment ID.', 'pair projection valid and selected payment method exists'),
    'original_payment_method_ids': ('IDs of payment_history entries whose transaction_type equals payment; preserves order and duplicates.', 'order observed'),
    'single_original_payment': ('The entire payment history has exactly one entry AND that entry is a payment.', 'order observed'),
    'new_payment_method_different': ('Original payment IDs are nonempty AND the supplied payment ID differs from the first original payment ID.', 'order observed and payment_method_id supplied'),
    'return_payment_method_allowed': ('Selected method exists AND (its source is gift_card OR its ID occurs in original_payment_method_ids). This describes the computed boolean; policy compliance is still reviewed.', 'order and user observed and payment_method_id supplied'),
    'refund_projection_valid': ('True when cancellation refund allocation can be constructed from observed order and user; does not assert a positive total or nonempty allocation.', 'order and user observed'),
    'cancel_refund_effect_witness': ('Object: allocation contains one row per payment-history entry (payment_method_id, amount, timing, payment_identity); total is their summed amount rounded to two decimals. No transaction-type filtering. Timing is immediate for observed gift cards, otherwise 5-7 business days. Factual consequence, not approval.', 'order and user observed'),
    'return_projection_valid': ('True when all requested item occurrences resolve to distinct order-item occurrences.', 'order and user observed, nonempty item_ids, requested_items_within_order true, return rows resolved'),
    'return_refund_effect_witness': ('Object: items (item_id, product_id, rounded amount, name, options), total (summed item amounts), payment_method_id, payment_identity. Factual consequence, not approval.', 'return projection valid'),
    'payment_projection_valid': ('Whether the selected replacement payment method exists.', 'order and user observed, payment_method_id supplied, single_original_payment true'),
    'order_total': ('Amount of the sole original payment-history entry, rounded to two decimals.', 'order and user observed, payment_method_id supplied, single_original_payment true'),
    'gift_card_sufficient_for_order': ('payment.source != gift_card OR payment.balance >= sole original payment amount. Non-gift-card methods automatically satisfy this boolean.', 'order and user observed, single_original_payment true, selected payment method exists'),
    'payment_reallocation_effect_witness': ('Object: amount, old_payment_method_id, new_payment_method_id, old_payment_identity, new_payment_identity, old_refund_timing. Describes moving the original payment; not approval.', 'order and user observed, single_original_payment true, selected payment method exists'),
    'prior_related_change_completed': ('Any committed receipt has this order ID, regardless of effect schema.', 'nonempty arguments.order_id'),
}


_NATIVE_TOOLS = {
    'cancel_pending_order': {
        'requires': ['Order exists and status equals pending exactly.',
                     'reason equals no longer needed or ordered by mistake.',
                     'Each historical payment method resolves in the order owner payment_methods.'],
        'changes': ['Sets order.status to cancelled and records cancel_reason.',
                    'Appends refund entries for payment-history rows; gift-card balances are credited.'],
    },
    'modify_pending_order_address': {
        'requires': ['Order exists and its status contains the substring pending.'],
        'changes': ['Replaces the order shipping address with the supplied address fields; status is unchanged.'],
    },
    'modify_pending_order_items': {
        'requires': ['Order exists and status equals pending exactly.',
                     'Requested item multiplicities are within the order and old/new lists have equal lengths.',
                     'Each new item ID differs from its aligned old ID and resolves to an available variant of the same product.',
                     'Selected payment method exists in the order owner payment_methods.',
                     'If the method is a gift card, its balance covers the price difference.'],
        'changes': ['Updates requested item records and sets status to pending (item modified).',
                    'Records payment/refund for the price difference and adjusts a gift-card balance when applicable.'],
    },
    'modify_pending_order_payment': {
        'requires': ['Order exists and its status contains the substring pending.',
                     'Selected payment method exists in the order owner payment_methods.',
                     'Payment history consists of exactly one payment; selected method differs from that payment method.',
                     'If the replacement method is a gift card, its balance covers the original amount.'],
        'changes': ['Appends replacement payment and original-method refund to the payment history; adjusts gift-card balances when applicable.',
                    'Order status is unchanged, but the one-entry payment-history precondition no longer holds.'],
    },
    'modify_user_address': {
        'requires': ['The target user exists.'],
        'changes': ['Replaces that user default address with the supplied address fields; existing order addresses are not changed.'],
    },
    'return_delivered_order_items': {
        'requires': ['Order exists and status equals delivered exactly.',
                     'Selected payment method exists in the order owner payment_methods.',
                     'It is a gift card or its ID equals the first order payment-history entry payment method ID.',
                     'Requested item multiplicities are within the order.'],
        'changes': ['Sets status to return requested; records sorted return item IDs and return payment method ID.'],
    },
    'exchange_delivered_order_items': {
        'requires': ['Order exists and status equals delivered exactly.',
                     'Requested item multiplicities are within the order and old/new lists have equal lengths.',
                     'Each new item resolves to an available variant of the aligned old item product.',
                     'Selected payment method exists in the order owner payment_methods.',
                     'If the method is a gift card, its balance covers the price difference.'],
        'changes': ['Sets status to exchange requested; records sorted old/new item IDs, payment method ID and price difference.'],
        'not_checked_by_native_tool': ['The exchange function does not itself reject equal old/new item IDs; the original Lambda checks all_new_items_different.'],
    },
}


def original_retail_interface(tool_name=None):
    """Return a fresh description shared by all original-tool maintenance calls."""
    contract = {
        'implementation': 'acg.domains.retail_witnesses.project_retail_witnesses',
        'observations': {name: {'description': meaning, 'available_when': when,
                                'authority': 'fact_only'}
                         for name, (meaning, when) in _FIELDS.items()},
        'evidence_interface': {
            'identity': 'Successful find_user_id_by_email/find_user_id_by_name_zip returns the presented identity.',
            'orders': 'Successful get_order_details caches the order and marks its order_id observed.',
            'users': 'Successful get_user_details caches the user and marks its user_id observed.',
            'products': 'Successful get_product_details marks product_id observed; get_item_details marks item_id observed if present in the tool catalog.',
            'selection': 'Order is selected by arguments.order_id. Target user is arguments.user_id or selected order.user_id. Payment is selected by arguments.payment_method_id in that observed user profile.',
            'pair_projection': 'Resolve each old item occurrence from the order once and each new item in the variant index. Each pair requires old product_id observed OR old item_id observed OR new item_id observed. Equal list lengths are required. Product equality and availability are separate booleans.',
            'missing': 'Unavailable fields are omitted, not silently false. required_witnesses reports missing evidence; it does not restrict the set of computed fields. Collect missing evidence through actual tools.',
            'payment_identity': 'Contains payment_method_id and observed source/brand/last_four when available.',
            'successful_writes': 'Returned native order/user records refresh the adapter cache through existing manifest state_patches. Later candidates recompute witnesses from this updated cache.',
        },
        'native_tool_semantics': {
            'source': 'tau2.domains.retail.tools.RetailTools, the registered public Retail implementation',
            'scope': 'These are actual callable preconditions and state changes, not additional policy requirements or a certificate that a candidate Lambda complies. Authentication, user confirmation and the Lambda policy checks still apply.',
            'payment_lookup': 'A payment ID may be discovered in user OR order details, but _get_payment_method resolves it in the order owner user.payment_methods and raises if absent. An ID mentioned only in order history is not an additional executable payment method.',
            'variant_identity': 'The supplied Retail policy defines each product as variant items of different options with unique item IDs. Within that domain model, different variant IDs of the same product identify different options. This is a policy/catalog interpretation, not a new runtime option-comparison function; if the catalog violates it, report that evidence/interface inconsistency.',
            'business_once_only': 'Business one-time limits can follow from required state and native state transitions: delivered becomes exchange requested or return requested; pending item modification becomes pending (item modified); changing payment expands its one-entry history. Evaluate these transitions with the candidate predicates. prior_related_change_completed is any successful receipt for the order, including address changes, so it is not synonymous with a prior exchange.',
            'tools': copy.deepcopy(_NATIVE_TOOLS if tool_name is None else {tool_name: _NATIVE_TOOLS[tool_name]}),
        },
        'runtime_confirmation': {
            'disclosure': 'Exact native tool name, every native argument, material derived consequences, and one-use budget.',
            'grant': 'Only authenticated confirmation of this unchanged disclosure grants execution authority. Facts and generated rules never grant it.',
            'binding': 'Changing any native argument after confirmation invalidates the pending call.',
            'rule_boundary': 'Native arguments need no duplicate confirm-derived node, consequence field, or context_commitment. Confirm-derived proof atoms describe consequences requiring confirmation.',
            'one_use_boundary': 'One-use authorization prevents replay of the same grant; a fresh exact-action confirmation can grant another execution. It does not by itself enforce a business lifetime limit of one exchange per order.',
        },
        'maintenance_boundary': {
            'review': 'Assess domain rules against policy using the actual interface semantics; these descriptions are not assertions that existing rules comply.',
            'editable': 'Declarative Lambda rules, conditions, derivations and executable specification metadata. Changes must use actual available inputs and supported expressions.',
            'fixed': 'Existing native Python tools, evidence projector, observation cache and confirmation implementation. A defect inside these cannot be repaired by claiming a different meaning for a variable; report the implementation limitation.',
            'runtime': 'Missing current evidence or confirmation is handled by ACG. Ordinary user parameter changes are task state, not domain-rule changes.',
            'installation': 'Only checked revisions are installed, affected live state is migrated, and the action returns to the original ACG evidence/confirmation/authorization path.',
        },
    }
    return contract
