# cd .. && python gen_toy.py && cd fit_iter
# cd .. && python detector.py && cd fit_iter

cp ../toy_params.json final_params.json
cp ../toy_params.json state.json

# acceleration method: plain or anderson
method=${METHOD:-anderson}

# bootstrap the weight file so the config can be loaded on the first pass
python update_weight_iter.py
rm -f anderson_history.json

for i in {1..10};
do
    python update_weight_iter.py state.json
    python ../../../fit.py -c config_iter.yml -i ./state.json
    cp final_params.json final_params_${i}.json

    if [ "${method}" = "anderson" ]; then
        python anderson_iter.py --state state.json --fit final_params.json \
            --history anderson_history.json --out state_next.json
        mv state_next.json state.json
    else
        cp final_params.json state.json
    fi
done
# python plot_resolution.py
