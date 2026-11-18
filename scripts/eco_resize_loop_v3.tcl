# eco_resize_loop_v3.tcl
# Run from the ORFS "flow" directory in the NORMAL shell:
#   DESIGN=gcd RUN_ID=gcd_p0.44 PERIOD=0.44 CLK_PERIOD=0.44 \
#     openroad -exit eco_resize_loop_v3.tcl 2>&1 | tee run.log
#   DESIGN=ibex RUN_ID=ibex_tight VARIANT=tight CLK_PERIOD=1.8 \
#     openroad -exit eco_resize_loop_v3.tcl 2>&1 | tee run_ibex.log
#
# Env vars:
#   DESIGN, RUN_ID      required
#   VARIANT             results subfolder (default base)
#   PLATFORM            default nangate45
#   PERIOD              gcd-only clock override (leave unset for ibex)
#   CLK_PERIOD          label written to the CSV (default = PERIOD or NA)
#   SAMPLE              fraction of non-critical cells to test (default 0.15)
#   MAX                 cap on number of ECOs (default unlimited)
#   OUT                 output CSV (default data/eco_runs.csv)
#   EPS                 improvement threshold in ns (default 1e-4 = 0.1 ps)

proc envd {k d} {
  if {[info exists ::env($k)]} { return $::env($k) }
  return $d
}

set design   $::env(DESIGN)
set run_id   $::env(RUN_ID)
set variant  [envd VARIANT base]
set platform [envd PLATFORM nangate45]
set sample   [envd SAMPLE 0.15]
set max_n    [envd MAX 100000000]
set csv      [envd OUT data/eco_runs.csv]
set eps      [envd EPS 1e-4]
set shard    [envd SHARD 0]
set nshards  [envd NSHARDS 1]
set idx 0
set resume_after [envd RESUME_AFTER ""]
set skipping [expr {$resume_after ne ""}]
set period   [envd PERIOD NA]
set clk_lbl  [envd CLK_PERIOD $period]
set base_dir "results/$platform/$design/$variant"

read_liberty platforms/$platform/lib/NangateOpenCellLibrary_typical.lib
read_db  $base_dir/6_final.odb
read_sdc $base_dir/6_final.sdc
source platforms/$platform/setRC.tcl

# gcd-only override (names are gcd specific). Skip for ibex.
if {$period ne "NA"} {
  create_clock -name core_clock -period $period [get_ports clk]
  create_clock -name vclk_core_clock -period $period
  set io [expr {$period * 0.2}]
  set_input_delay  $io -clock vclk_core_clock [all_inputs -no_clocks]
  set_output_delay $io -clock vclk_core_clock [all_outputs]
}

estimate_parasitics -placement

proc measure {} {
  set wns [expr {[sta::worst_slack_cmd max] * 1e9}]
  set tns [expr {[sta::total_negative_slack_cmd max] * 1e9}]
  set n -1
  if {[catch {
    set n [llength [sta::find_timing_paths -path_delay max \
            -group_path_count 100000 -unique_paths_to_endpoint \
            -slack_max 0.0]]
  }]} {
    catch {
      set n [llength [sta::find_timing_paths -path_delay max \
              -group_count 100000 -unique_paths_to_endpoint \
              -slack_max 0.0]]
    }
  }
  return [list $wns $tns $n]
}

proc lib_area {name} {
  set a "NA"
  catch { set a [get_property [get_lib_cells */$name] area] }
  return $a
}

# returns {slack_ns fanout}; "NA" if unavailable
proc feats {inst} {
  set slack NA
  set fo NA
  catch {
    set op [lindex [get_pins -of_objects $inst -filter "direction == output"] 0]
    set s [get_property $op slack_max]
    if {[string is double -strict $s] && abs($s) < 1e6} { set slack $s }
    set net [get_nets -of_objects $op]
    set fo [llength [get_pins -of_objects $net -filter "direction == input"]]
  }
  return [list $slack $fo]
}

lassign [measure] b_wns b_tns b_viol
puts "BASELINE: wns=$b_wns tns=$b_tns violations=$b_viol"

file mkdir [file dirname $csv]
set new_file [expr {![file exists $csv]}]
set f [open $csv a]
if {$new_file} {
  puts $f "design,run_id,clk_period,before_wns,before_tns,before_violations,action_type,action_cell,cell_type,drive_from,cell_slack,fanout,action_from,action_to,area_delta,after_wns,after_tns,after_violations,improvement_wns,improvement_tns,improved_wns,improved_tns,improved"
}

expr {srand(42)}
set count 0
set skipped 0
foreach inst [get_cells *] {
  if {$count >= $max_n} break
  set name [get_full_name $inst]
  set from [get_property $inst ref_name]

  if {$skipping} {
    if {$name eq $resume_after} {
      set skipping 0
      puts "Resuming after cell $name"
    }
    continue
  }

  if {[string match DFF* $from] || [string match CLKBUF* $from] || [string match *clkbuf* $name] \
      || [string match FILL* $from] || [string match TAP* $from] || [string match ANTENNA* $from]} continue
  if {![regexp {^(.*)_X([0-9]+)$} $from -> stem drive]} continue
  set to "${stem}_X[expr {$drive * 2}]"
  set lib_new [get_lib_cells */$to]
  if {$lib_new eq ""} continue

  incr idx
  if {[expr {$idx % $nshards}] != $shard} continue

  lassign [feats $inst] cslack fo
  set crit [expr {($cslack ne "NA") && ($cslack < 0)}]
  if {!$crit && ([expr {rand()}] > $sample)} { incr skipped; continue }

  set a_delta "NA"
  catch { set a_delta [expr {[lib_area $to] - [lib_area $from]}] }

  replace_cell $inst $lib_new
  set got [get_property $inst ref_name]
  if {$got ne $to} {
    puts "REPLACE_FAIL $name wanted $to got $got"
    continue
  }
  estimate_parasitics -placement
  lassign [measure] a_wns a_tns a_viol

  set imp_wns [expr {$a_wns - $b_wns}]
  set imp_tns [expr {$a_tns - $b_tns}]
  set iw [expr {$imp_wns > $eps ? "yes" : "no"}]
  set it [expr {$imp_tns > $eps ? "yes" : "no"}]
  set im [expr {($iw eq "yes" || $it eq "yes") ? "yes" : "no"}]

  puts $f [join [list $design $run_id $clk_lbl $b_wns $b_tns $b_viol resize $name $stem $drive $cslack $fo $from $to $a_delta $a_wns $a_tns $a_viol $imp_wns $imp_tns $iw $it $im] ","]
  flush $f

  replace_cell $inst [get_lib_cells */$from]
  estimate_parasitics -placement
  set chk [expr {[sta::total_negative_slack_cmd max] * 1e9}]
  if {abs($chk - $b_tns) > 1e-6} {
    puts "DRIFT after reverting $name: tns=$chk baseline=$b_tns"
    set b_tns $chk
  }

  incr count
  if {$count % 25 == 0} { puts "  ... $count ECOs done" }
}
close $f
if {$skipping} { puts "RESUME_WARN: cell $resume_after was never found, nothing was processed" }
puts "Done: $count ECO rows appended to $csv (skipped $skipped non-critical cells)"
