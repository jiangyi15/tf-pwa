# cd .. && python gen_toy.py && cd fit_iter
# cd .. && python detector.py && cd fit_iter

cp ../toy_params.json final_params.json
# python update_weight_iter.py final_params.json
for i in {1..10};
do
    python update_weight_iter.py final_params.json
    python ../../../fit.py -c config_iter.yml -i ./final_params.json
    cp final_params.json final_params_${i}.json
done
# python plot_resolution.py
