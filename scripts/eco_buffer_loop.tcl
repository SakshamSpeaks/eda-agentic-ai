# eco_buffer_loop.tcl
# Buffer-insertion ECOs. Run from the ORFS "flow" directory in the NORMAL shell.
#
#   gcd test:
#   DESIGN=gcd RUN_ID=gcd_buf_p0.44 PERIOD=0.44 CLK_PERIOD=0.44 MAX=6 \
#     OUT=data/buf_test.csv openroad -exit eco_buffer_loop.tcl 2>&1 | tee run_buf.log
#
#   ibex:
#   DESIGN=ibex RUN_ID=ibex_buf VARIANT=tight CLK_PERIOD=1.9 \
#     OUT=data/eco_ibex_buf.csv openroad -exit eco_buffer_loop.tcl
#
# Env: DESIGN RUN_ID (required); VARIANT PLATFORM PERIOD CLK_PERIOD SAMPLE MAX
#      OUT EPS SHARD NSHARDS MINFO (min fanout, default 3) MARGIN (ns, default 0.02)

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
set csv      [envd OUT data/eco_buf.csv]
set eps      [envd EPS 1e-4]
set shard    [envd SHARD 0]
set nshards  [envd NSHARDS 1]
set minfo    [envd MINFO 3]
set margin   [envd MARGIN 0.02]
set period   [envd PERIOD NA]
set clk_lbl  [envd CLK_PERIOD $period]
set base_dir "results/$platform/$design/$variant"

# {mode buffer_cell}
set variants {
  {noncrit BUF_X2}
  {noncrit BUF_X4}
  {all BUF_X4}
}

read_liberty platforms/$platform/lib/NangateOpenCellLibrary_typical.lib
read_db  $base_dir/6_final.odb
read_sdc $base_dir/6_final.sdc
source platforms/$platform/setRC.tcl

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

proc pin_slack {pin} {
  set s 1000.0
  catch {
    set v [get_property $pin slack_max]
    if {[string is double -strict $v] && abs($v) < 1e6} { set s $v }
  }
  return $s
}

# Insert a buffer; returns the full name of the new buffer instance, or "" on failure.
# mode noncrit passes -load_pins, mode all buffers the whole net.
# The new buffer is found as the new load pin on the original net, so this does not
# depend on how insert_buffer names the instance. Never retries after a success.
proc try_insert {bc net pins bname nname mode origpins drvname} {
  set netname [get_full_name $net]
  set err ""
  foreach attempt {0 1} {
    if {$attempt == 0} {
      set args [list -buffer_cell [get_lib_cells */$bc] -net $net]
    } else {
      set args [list -buffer_cell $bc -net $netname]
    }
    lappend args -buffer_name $bname -net_name $nname
    if {$mode eq "noncrit"} { lappend args -load_pins $pins }
    if {[catch {insert_buffer {*}$args} err]} { continue }
    # 1) by requested name (works if insert_buffer used it as given or as a prefix)
    set byname [get_cells -quiet "${bname}*"]
    if {[llength $byname] > 0} { return [get_full_name [lindex $byname 0]] }
    # 2) as a new load pin on the original net
    foreach p [get_pins -of_objects $net -filter "direction == input"] {
      if {[lsearch -exact $origpins [get_full_name $p]] < 0} {
        return [get_full_name [get_cells -of_objects $p]]
      }
    }
    # 3) as a new driver of the original net (buffer placed at the driver)
    foreach p [get_pins -of_objects $net -filter "direction == output"] {
      set cn [get_full_name [get_cells -of_objects $p]]
      if {$cn ne $drvname} { return $cn }
    }
    puts "INSERT_LOST net=$netname: buffer inserted but not found"
    exit 1
  }
  puts "INSERT_FAIL net=$netname buf=$bc err=$err"
  return ""
}

lassign [measure] b_wns b_tns b_viol
puts "BASELINE: wns=$b_wns tns=$b_tns violations=$b_viol"

file mkdir [file dirname $csv]
set new_file [expr {![file exists $csv]}]
set f [open $csv a]
if {$new_file} {
  puts $f "design,run_id,clk_period,before_wns,before_tns,before_violations,action_type,action_cell,cell_type,drive_from,cell_slack,fanout,action_from,action_to,area_delta,after_wns,after_tns,after_violations,improvement_wns,improvement_tns,improved_wns,improved_tns,improved,n_loads_moved,n_crit_loads"
}

expr {srand(42)}
set count 0
set serial 0
set idx 0
set resume_after [envd RESUME_AFTER ""]
set skipping [expr {$resume_after ne ""}]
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

  if {[string match CLKBUF* $from] || [string match *clkbuf* $name] \
      || [string match FILL* $from] || [string match TAP* $from] || [string match ANTENNA* $from]} continue

  set outp [lindex [get_pins -of_objects $inst -filter "direction == output"] 0]
  if {$outp eq ""} continue
  set net [get_nets -of_objects $outp]
  if {$net eq ""} continue
  set loads [get_pins -of_objects $net -filter "direction == input"]
  set fo [llength $loads]
  if {$fo < $minfo} continue

  incr idx
  if {[expr {$idx % $nshards}] != $shard} continue

  set dslack [pin_slack $outp]
  set crit [expr {$dslack < 0}]
  if {!$crit && ([expr {rand()}] > $sample)} continue

  # classify loads by slack
  set lslacks {}
  set minslack 1000.0
  foreach p $loads {
    set s [pin_slack $p]
    lappend lslacks [list [get_full_name $p] $s]
    if {$s < $minslack} { set minslack $s }
  }
  set critpins {}
  set noncritpins {}
  set allpins {}
  foreach e $lslacks {
    lassign $e pn s
    lappend allpins $pn
    if {$s <= $minslack + $margin} { lappend critpins $pn } else { lappend noncritpins $pn }
  }

  regexp {^(.*)_X([0-9]+)$} $from -> stem drive
  if {![info exists stem]} { set stem $from; set drive NA }
  set netname [get_full_name $net]

  foreach v $variants {
    if {$count >= $max_n} break
    lassign $v mode bc
    if {$mode eq "noncrit"} {
      if {[llength $noncritpins] == 0 || [llength $critpins] == 0} continue
      set pins $noncritpins
      set nmoved [llength $noncritpins]
    } else {
      set pins $allpins
      set nmoved $fo
    }

    incr serial
    set bname [format "eco_buf_%06d" $serial]
    set nname [format "eco_net_%06d" $serial]
    set bname_actual [try_insert $bc $net $pins $bname $nname $mode $allpins $name]
    if {$bname_actual eq ""} continue

    estimate_parasitics -placement
    lassign [measure] a_wns a_tns a_viol
    set imp_wns [expr {$a_wns - $b_wns}]
    set imp_tns [expr {$a_tns - $b_tns}]
    set iw [expr {$imp_wns > $eps ? "yes" : "no"}]
    set it [expr {$imp_tns > $eps ? "yes" : "no"}]
    set im [expr {($iw eq "yes" || $it eq "yes") ? "yes" : "no"}]

    puts $f [join [list $design $run_id $clk_lbl $b_wns $b_tns $b_viol buffer_$mode $name $stem $drive $dslack $fo $netname $bc [lib_area $bc] $a_wns $a_tns $a_viol $imp_wns $imp_tns $iw $it $im $nmoved [llength $critpins]] ","]
    flush $f

    # undo
    if {[catch {remove_buffers [get_cells $bname_actual]} err]} {
      puts "REMOVE_FAIL $bname_actual: $err"
      close $f
      exit 1
    }
    # the original net can be merged away by remove_buffers: look it up again
    set net [get_nets -of_objects $outp]
    set fo_now [llength [get_pins -of_objects $net -filter "direction == input"]]
    if {$fo_now != $fo} {
      puts "NET_NOT_RESTORED net=$netname fanout was $fo, now $fo_now"
      close $f
      exit 1
    }
    estimate_parasitics -placement
    set chk [expr {[sta::total_negative_slack_cmd max] * 1e9}]
    if {abs($chk - $b_tns) > 1e-6} {
      puts "DRIFT after removing $bname: tns=$chk baseline=$b_tns"
      close $f
      exit 1
    }
    incr count
    if {$count % 25 == 0} { puts "  ... $count buffer ECOs done" }
  }
}
close $f
if {$skipping} { puts "RESUME_WARN: cell $resume_after was never found, nothing was processed" }
puts "Done: $count buffer ECO rows appended to $csv"
