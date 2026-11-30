"""Compose limited cooked vegetable/staple ideas from available ingredients.

No restaurant, price, timing, nutrition or medical suitability claims. Drinking
water is disclosed, never assumed to be available without qualification.
"""
from itertools import combinations

VEGETABLES={'白菜','青菜','菠菜','西兰花','胡萝卜','土豆','番茄','南瓜','黄瓜','冬瓜','丝瓜','西葫芦','油麦菜','芦笋'}
STAPLES={'大米','小米','红薯','紫薯','燕麦'}

def available_plans(plan, option_type):
    if plan.available is None:return []
    allowed=plan.available-plan.forbidden
    vegetables=sorted(allowed & VEGETABLES)
    grains=sorted(allowed & {'大米','小米','燕麦'})
    roots=sorted(allowed & {'红薯','紫薯'})
    rows=[]
    def add(name,detail,items,tags):
        rows.append(option_type(name,detail,frozenset(items),frozenset(tags)))
    for vegetable in vegetables:
        for grain in grains:
            add(vegetable+grain+'粥','如果有可饮用水，可把'+grain+'煮成粥，加入处理好的'+vegetable+'并煮熟，不另加油、盐或其他配料',{vegetable,grain},{'粥','素'})
    for root in roots:
        for grain in grains:
            add(root+grain+'粥','如果有可饮用水，可将洗净切块的'+root+'与'+grain+'一起煮熟成粥，不另加其他配料',{root,grain},{'粥','素'})
    for left,right in combinations(vegetables,2):
        add(left+right+'汤','如果有可饮用水，可将处理好的'+left+'和'+right+'煮熟做汤，不另加其他配料',{left,right},{'汤','素'})
    # Do not pad requested counts by relabelling the same ingredient/method pair.
    return rows
